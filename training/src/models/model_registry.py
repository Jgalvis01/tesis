"""
Registro de builders de modelos.

Mismo patrón que stage_registry.py de preprocessing:
mapea nombre de arquitectura (string del YAML) a su función builder.
"""


class ModelRegistry:
    """
    Registro central de builders de arquitecturas CNN.

    Uso:
        registry = ModelRegistry()
        registry.register('resnet50', resnet50_builder)
        builder = registry.get('resnet50')
        model = builder.build(input_shape, n_classes)
    """

    def __init__(self):
        self._builders = {}

    def register(self, name: str, builder_module):
        """
        Registra un módulo builder bajo un nombre.

        Args:
            name: Nombre de la arquitectura (ej. 'resnet50').
            builder_module: Módulo que expone build(), get_preprocess_fn(),
                            get_unfreeze_prefix().
        """
        self._builders[name] = builder_module

    def get(self, name: str):
        """
        Retorna el módulo builder registrado.

        Raises:
            KeyError: Si la arquitectura no está registrada.
        """
        if name not in self._builders:
            available = ', '.join(self._builders.keys())
            raise KeyError(
                f"Arquitectura '{name}' no registrada. "
                f"Disponibles: {available}"
            )
        return self._builders[name]

    def list_available(self) -> list:
        """Retorna los nombres de arquitecturas registradas."""
        return list(self._builders.keys())
