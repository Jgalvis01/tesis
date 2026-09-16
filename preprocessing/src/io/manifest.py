import json
import pandas as pd
from pathlib import Path

class ManifestGenerator:
    """
    Generación del manifest por imagen.
    Sustenta los ablation studies.
    """
    
    def __init__(self, manifest_path: str | Path):
        self.manifest_path = Path(manifest_path)
        self.records = []

    def add_record(self, original_path: str, output_path: str, applied_stages: list, parameters: dict, warnings: list = None):
        """
        Agrega un registro al manifest.
        """
        self.records.append({
            'original_path': str(original_path),
            'output_path': str(output_path),
            'applied_stages': applied_stages,
            'parameters': parameters,
            'warnings': warnings or []
        })

    def save(self, format: str = 'json'):
        """
        Guarda el manifest en disco.
        """
        if not self.records:
            return
            
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == 'json':
            with open(self.manifest_path, 'w', encoding='utf-8') as f:
                json.dump(self.records, f, indent=4)
        elif format == 'csv':
            df = pd.DataFrame(self.records)
            df.to_csv(self.manifest_path, index=False)
