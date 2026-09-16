class StageRegistry:
    """
    Registro de etapas disponibles para el pipeline.
    Permite intercambiar implementaciones.
    """
    def __init__(self):
        self.stages = {}

    def register(self, name: str, stage_func):
        self.stages[name] = stage_func

    def get(self, name: str):
        if name not in self.stages:
            raise KeyError(f"Etapa '{name}' no registrada.")
        return self.stages[name]

# Instancia global por conveniencia
registry = StageRegistry()
