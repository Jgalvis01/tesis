import pandas as pd
from collections import Counter


class ClassBalancer:
    """
    Sobremuestreo de clases minoritarias para augmentation.
    
    Proporciona dos modos de uso:
    
    1. compute_augmentation_plan(): Dado un mapping {image_id: label},
       calcula cuántas variantes aumentadas generar por cada imagen,
       asignando más variantes a las clases con menos representación.
    
    2. balance(): Método legacy que opera sobre un DataFrame completo
       replicando filas de clases minoritarias (oversampling directo).
    """

    @staticmethod
    def compute_augmentation_plan(
        labels: dict,
        base_variants: int = 3,
        strategy: str = 'oversample'
    ) -> dict:
        """
        Calcula cuántas variantes aumentadas generar por imagen.
        
        Las clases minoritarias reciben más variantes para equilibrar
        la distribución. La clase mayoritaria recibe base_variants.
        
        Args:
            labels: Diccionario {image_id: label} con la etiqueta de cada imagen.
            base_variants: Variantes mínimas para la clase mayoritaria.
            strategy: 'oversample' para sobremuestreo, cualquier otro valor
                      retorna base_variants para todas las imágenes.
        
        Returns:
            Diccionario {image_id: n_variantes}.
        
        Ejemplo:
            Si hay 6000 nevus y 1000 melanomas con base_variants=3:
            - Cada nevus → 3 variantes (clase mayoritaria, sin extra)
            - Cada melanoma → 3 × round(6000/1000) = 3 × 6 = 18 variantes
        """
        if strategy != 'oversample':
            return {img_id: base_variants for img_id in labels}

        class_counts = Counter(labels.values())
        max_count = max(class_counts.values())

        plan = {}
        for img_id, label in labels.items():
            # Factor de sobremuestreo: cuántas veces más muestras necesita esta clase
            ratio = max_count / class_counts[label]
            plan[img_id] = max(base_variants, round(base_variants * ratio))

        return plan

    @staticmethod
    def balance(metadata: pd.DataFrame, strategy='oversample') -> pd.DataFrame:
        """
        Equilibra el dataset de entrenamiento replicando filas de clases minoritarias.
        Opera sobre un DataFrame de pandas (método legacy, mantenido por compatibilidad).
        """
        if strategy != 'oversample':
            return metadata

        # Contar muestras por clase
        class_counts = metadata['label'].value_counts()
        max_count = class_counts.max()

        balanced_dfs = []
        for label, count in class_counts.items():
            df_class = metadata[metadata['label'] == label]
            # Muestreo con reemplazo para alcanzar max_count
            df_class_oversampled = df_class.sample(n=max_count, replace=True, random_state=42)
            balanced_dfs.append(df_class_oversampled)

        balanced_df = pd.concat(balanced_dfs, ignore_index=True)
        # Mezclar el resultado final
        return balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)
