"""
Motor de entrenamiento en dos fases (transfer learning).

Fase 1 — Entrenamiento del cabezal (backbone congelado):
    Solo se entrenan las capas nuevas (GAP + Dense + Softmax).
    Learning rate alto (1e-3).

Fase 2 — Fine-tuning (bloques superiores descongelados):
    Se descongelan las capas de los últimos bloque(s) del backbone.
    Las capas BatchNormalization se mantienen en modo inferencia
    (training=False) incluso durante fine-tuning — con batch sizes
    moderados (~32), reentrenar BatchNorm con class_weights altos
    puede desestabilizar el entrenamiento. Esto es la recomendación
    oficial de Keras para transfer learning.
    Learning rate bajo (1e-5), dos órdenes de magnitud menor.

Cambios v2 (2026-09-24):
    _selective_unfreeze ahora acepta prefijos múltiples separados por
    coma (ej. "conv4_block,conv5_block"), permitiendo descongelar varios
    bloques en la Fase 2 sin cambiar la firma pública del método.
"""

import logging

import tensorflow as tf
from src.training.loss_functions import get_loss

logger = logging.getLogger('training')


class Trainer:
    """
    Ejecuta el entrenamiento completo en dos fases.

    Uso:
        trainer = Trainer(model, base_model, config, builder_module)
        history = trainer.train(train_ds, val_ds, callbacks, class_weight_dict)
    """

    def __init__(self, model: tf.keras.Model, base_model, config: dict, builder_module):
        """
        Args:
            model: Modelo completo (backbone + cabezal).
            base_model: Backbone extraído (para congelar/descongelar).
            config: Diccionario completo de training_config.yaml.
            builder_module: Módulo builder con get_unfreeze_prefix().
        """
        self.model = model
        self.base_model = base_model
        self.config = config
        self.builder_module = builder_module

    def train(
        self,
        train_ds: tf.data.Dataset,
        val_ds: tf.data.Dataset,
        callbacks_phase1: list,
        callbacks_phase2: list,
        class_weight_dict: dict = None,
        mel_class_index: int = None
    ) -> dict:
        """
        Ejecuta ambas fases de entrenamiento.

        Args:
            train_ds: Dataset de entrenamiento.
            val_ds: Dataset de validación.
            callbacks_phase1: Callbacks para la fase 1.
            callbacks_phase2: Callbacks para la fase 2.
            class_weight_dict: Pesos por clase (opcional).
            mel_class_index: Índice de la clase 'mel' para Recall.

        Returns:
            Diccionario con las historias de ambas fases:
            {'phase1': History, 'phase2': History}
        """
        max_epochs = self.config.get('max_epochs', 100)
        metrics = self._build_metrics(mel_class_index)

        if self.base_model is None:
            scratch = self.config.get('scratch', {})
            self.model.compile(
                optimizer=tf.keras.optimizers.Adam(
                    learning_rate=scratch.get('learning_rate', 1e-3), clipnorm=1.0
                ),
                loss=get_loss(self.config),
                metrics=metrics,
            )
            history = self.model.fit(
                train_ds, validation_data=val_ds,
                epochs=scratch.get('epochs', max_epochs),
                callbacks=callbacks_phase1, verbose=1,
            )
            return {'phase1': history, 'phase2': None}

        # ── Fase 1: Cabezal (backbone congelado) ──────────────────────
        logger.info("=" * 60)
        logger.info("FASE 1 — Entrenamiento del cabezal (backbone congelado)")
        logger.info("=" * 60)

        self.base_model.trainable = False
        phase1_lr = self.config.get('phase1', {}).get('learning_rate', 1e-3)

        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=phase1_lr, clipnorm=1.0),
            loss=get_loss(self.config),
            metrics=metrics
        )

        trainable_count = sum(
            tf.keras.backend.count_params(w)
            for w in self.model.trainable_weights
        )
        total_count = sum(
            tf.keras.backend.count_params(w)
            for w in self.model.weights
        )
        logger.info(
            f"Parámetros: {total_count:,} totales, "
            f"{trainable_count:,} entrenables (solo cabezal)"
        )

        history_phase1 = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=self.config.get('phase1', {}).get('epochs', max_epochs),
            callbacks=callbacks_phase1,
            verbose=1
        )

        # ── Fase 2: Fine-tuning (último bloque descongelado) ──────────
        phase2_conf = self.config.get('phase2', {})
        if not phase2_conf.get('enabled', True):
            logger.info("Fase 2 desactivada en configuración. Finalizando.")
            return {'phase1': history_phase1, 'phase2': None}

        logger.info("=" * 60)
        logger.info("FASE 2 — Fine-tuning (último bloque descongelado)")
        logger.info("=" * 60)

        # Descongelar selectivamente
        unfreeze_prefix = self.builder_module.get_unfreeze_prefix()
        self._selective_unfreeze(
            unfreeze_prefix,
            bn_trainable=phase2_conf.get('bn_trainable', False),
        )

        phase2_lr = phase2_conf.get('learning_rate', 1e-5)

        # Recompilar con learning rate reducido
        # NOTA: Las métricas se reconstruyen porque compile() las reinicia
        metrics_p2 = self._build_metrics(mel_class_index)
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=self._phase2_learning_rate(phase2_conf, train_ds),
                clipnorm=1.0,
            ),
            loss=get_loss(self.config),
            metrics=metrics_p2
        )

        trainable_count_p2 = sum(
            tf.keras.backend.count_params(w)
            for w in self.model.trainable_weights
        )
        logger.info(
            f"Parámetros entrenables (fine-tuning): {trainable_count_p2:,} "
            f"(descongeladas capas con prefijo '{unfreeze_prefix}')"
        )

        history_phase2 = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=phase2_conf.get('epochs', 60),
            callbacks=callbacks_phase2,
            verbose=1
        )

        return {'phase1': history_phase1, 'phase2': history_phase2}

    def train_phase2_only(
        self,
        train_ds: tf.data.Dataset,
        val_ds: tf.data.Dataset,
        callbacks_phase2: list,
        class_weight_dict: dict = None,
        mel_class_index: int = None
    ) -> dict:
        """
        Ejecuta solo la fase 2 (fine-tuning) para reanudación.

        Usado cuando --resume detecta que la fase 1 ya se completó
        y solo queda ejecutar fine-tuning.

        Args:
            train_ds: Dataset de entrenamiento.
            val_ds: Dataset de validación.
            callbacks_phase2: Callbacks para la fase 2.
            class_weight_dict: Pesos por clase (opcional).
            mel_class_index: Índice de la clase 'mel' para Recall.

        Returns:
            Diccionario {'phase1': None, 'phase2': History}
        """
        max_epochs = self.config.get('max_epochs', 100)

        phase2_conf = self.config.get('phase2', {})
        if not phase2_conf.get('enabled', True):
            logger.info("Fase 2 desactivada en configuración. Nada que reanudar.")
            return {'phase1': None, 'phase2': None}

        logger.info("=" * 60)
        logger.info("REANUDACIÓN — FASE 2 (Fine-tuning)")
        logger.info("=" * 60)

        # Descongelar selectivamente
        unfreeze_prefix = self.builder_module.get_unfreeze_prefix()
        self._selective_unfreeze(
            unfreeze_prefix,
            bn_trainable=phase2_conf.get('bn_trainable', False),
        )

        phase2_lr = phase2_conf.get('learning_rate', 1e-5)
        metrics_p2 = self._build_metrics(mel_class_index)

        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(
                learning_rate=self._phase2_learning_rate(phase2_conf, train_ds),
            ),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(),
            metrics=metrics_p2
        )

        trainable_count = sum(
            tf.keras.backend.count_params(w)
            for w in self.model.trainable_weights
        )
        logger.info(
            f"Parámetros entrenables (fine-tuning): {trainable_count:,} "
            f"(descongeladas capas con prefijo '{unfreeze_prefix}')"
        )

        history_phase2 = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=max_epochs,
            callbacks=callbacks_phase2,
            verbose=1
        )

        return {'phase1': None, 'phase2': history_phase2}

    def _phase2_learning_rate(self, phase2_conf: dict, train_ds):
        """Return the configured phase-2 LR, optionally as a cosine schedule."""
        initial = float(phase2_conf.get('learning_rate', 1e-5))
        if phase2_conf.get('lr_schedule') == 'cosine_warmup':
            return float(phase2_conf.get('lr_start', 1e-5))
        return initial

    def _selective_unfreeze(self, prefix: str, bn_trainable: bool = False):
        """
        Descongelar selectivamente las capas del backbone.

        Acepta un prefijo simple (ej. "conv5_block") o múltiples prefijos
        separados por coma (ej. "conv4_block,conv5_block") para descongelar
        varios bloques simultáneamente.

        Solo descongelar capas cuyo nombre empieza con alguno de los
        prefijos dados. Las capas BatchNormalization se dejan como
        entrenables=True pero el modelo se invoca con training=False en
        el forward pass (esto se maneja porque el modelo fue construido
        con la API funcional y base_model(inputs, training=False)).

        Estrategia: marcar todo el backbone como trainable=True, luego
        recongelar todo lo que NO comience con ninguno de los prefijos.
        """
        if prefix in ("all_except_bn", "conv4_block"):
            for layer in self.base_model.layers:
                layer.trainable = (
                    bn_trainable or
                    not isinstance(layer, tf.keras.layers.BatchNormalization)
                )
            return
        self.base_model.trainable = True

        # Soportar prefijos múltiples separados por coma
        prefixes = [p.strip() for p in prefix.split(',')]

        unfrozen_count = 0
        frozen_count = 0
        bn_count = 0

        for layer in self.base_model.layers:
            matches_prefix = any(layer.name.startswith(p) for p in prefixes)
            if matches_prefix:
                # Capa del bloque a descongelar
                layer.trainable = True
                unfrozen_count += 1

                # BatchNormalization: trainable=True permite ajustar gamma/beta,
                # pero training=False en el forward pass evita recalcular
                # media/varianza móvil (que se desestabiliza con class_weights
                # altos y batch_size moderado).
                if isinstance(layer, tf.keras.layers.BatchNormalization) and not bn_trainable:
                    layer.trainable = False
                    bn_count += 1
            else:
                # Capa de bloques anteriores: recongelar
                layer.trainable = False
                frozen_count += 1

        logger.info(
            f"Fine-tuning: {unfrozen_count} capas descongeladas "
            f"({bn_count} BatchNorm en modo inferencia), "
            f"{frozen_count} capas congeladas | prefijos: {prefixes}"
        )

    def _build_metrics(self, mel_class_index: int = None) -> list:
        """
        Construye las métricas de entrenamiento.

        Incluye accuracy general y recall de melanoma específico
        (la prioridad clínica del anteproyecto es minimizar falsos
        negativos de melanoma).
        """
        metrics = [
            tf.keras.metrics.SparseCategoricalAccuracy(name='accuracy')
        ]

        if mel_class_index is not None:
            # Recall específico para la clase melanoma
            # Usamos un wrapper custom porque Recall(class_id=N) en
            # Keras 3 no soporta etiquetas sparse (enteros) — espera
            # one-hot. Este wrapper convierte sobre la marcha.
            metrics.append(
                SparseClassRecall(
                    class_id=mel_class_index,
                    name='recall_mel'
                )
            )

        return metrics


class SparseClassRecall(tf.keras.metrics.Metric):
    """
    Recall para una clase específica con etiquetas sparse (enteros).

    Keras 3's Recall(class_id=N) falla con SparseCategoricalCrossentropy
    porque intenta hacer y_true[:, N] sobre un tensor 1D.

    Este wrapper convierte y_true de enteros a one-hot antes de delegar
    al cálculo binario de Recall para la clase indicada.
    """

    def __init__(self, class_id: int = 4, name: str = 'sparse_class_recall', **kwargs):
        super().__init__(name=name, **kwargs)
        self.class_id = class_id
        # Keras 3 (TF 2.16+): add_variable() fue eliminado, usar add_weight()
        # shape=() es obligatorio en la nueva API — escalar, no vector
        self.true_positives = self.add_weight(
            name='true_positives', shape=(), initializer='zeros'
        )
        self.false_negatives = self.add_weight(
            name='false_negatives', shape=(), initializer='zeros'
        )

    def update_state(self, y_true, y_pred, sample_weight=None):
        # y_true: (batch,) enteros  |  y_pred: (batch, n_classes) softmax
        y_true = tf.cast(tf.squeeze(y_true), tf.int32)
        y_true_binary = tf.cast(tf.equal(y_true, self.class_id), tf.float32)
        y_pred_binary = tf.cast(
            tf.equal(tf.argmax(y_pred, axis=-1), self.class_id), tf.float32
        )

        tp = tf.reduce_sum(y_true_binary * y_pred_binary)
        fn = tf.reduce_sum(y_true_binary * (1.0 - y_pred_binary))

        self.true_positives.assign_add(tp)
        self.false_negatives.assign_add(fn)

    def result(self):
        denominator = self.true_positives + self.false_negatives
        return tf.cond(
            denominator > 0,
            lambda: self.true_positives / denominator,
            lambda: tf.constant(0.0)
        )

    def reset_state(self):
        self.true_positives.assign(0.0)
        self.false_negatives.assign(0.0)

    def get_config(self):
        config = super().get_config()
        config['class_id'] = self.class_id
        return config
