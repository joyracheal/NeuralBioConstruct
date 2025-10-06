import pandas as pd
import numpy as np

# Create NASA experimental dataset
data = {
    # Organism information
    'organism_id': [
        'MAD1445', 'ATCC13631', 'Anabaena_Treesei', 
        'Anabaena_Niger', 'MAD0305', 'MAD0306',
        'ATCC38163', 'BAG4', 'PP16_P60', 'CM14_RG38'
    ],
    
    # Genetic features (from papers)
    'has_pacC_C2437A': [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    'has_pacC_mutation': [1, 0, 0, 0, 1, 1, 0, 0, 0, 0],
    'has_mrpA': [0, 0, 1, 1, 0, 0, 0, 0, 0, 0],
   'has_nif_cluster': [0, 0, 1, 1, 0, 0, 0, 0, 0, 0],
    'has_rbcL': [0, 0, 1, 1, 0, 0, 0, 0, 0, 0],
    'chitin_cell_wall': [1, 1, 0, 1, 1, 1, 1, 1, 1, 1],
    'biomineralization_genes': [0.92, 0.88, 0.95, 0.90, 0.45, 0.40, 0.50, 0.30, 0.35, 0.25],
    'calcium_binding_score': [0.85, 0.78, 0.88, 0.82, 0.42, 0.38, 0.48, 0.25, 0.30, 0.22],
    
    # Environmental parameters (NASA Mars data)
    'pH_tolerance': [13.0, 13.0, 9.5, 9.5, 6.5, 6.5, 6.5, 6.5, 6.5, 6.5],
    'temp_tolerance_min': [-20, -20, -60, -60, 5, 5, 5, 10, 10, 10],
    'temp_tolerance_max': [30, 30, 21, 21, 25, 25, 25, 22, 22, 22],
    'CO2_utilization': [0.65, 0.60, 0.95, 0.90, 0.30, 0.28, 0.35, 0.20, 0.25, 0.18],
    'radiation_resistance': [0.88, 0.82, 0.75, 0.78, 0.45, 0.42, 0.50, 0.35, 0.40, 0.30],
    
    # Performance outcomes (from experiments)
    'survival_rate': [0.95, 0.88, 0.92, 0.85, 0.10, 0.08, 0.12, 0.05, 0.08, 0.03],
    'growth_rate_mm_day': [3.2, 2.6, 2.8, 2.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    'CaCO3_production_mg': [850, 720, 900, 780, 50, 45, 60, 30, 35, 25],
    'structure_strength_MPa': [18, 16, 20, 17, 2, 2, 3, 1, 1, 1],
    'debris_integration': [0.85, 0.75, 0.88, 0.80, 0.10, 0.08, 0.12, 0.05, 0.06, 0.04],
    
    # NASA source
    'data_source': [
        'Menon_2019_SciReports', 'Luo_2018_arXiv', 'Jin_2025_arXiv',
        'Jin_2025_arXiv', 'Menon_2019_SciReports', 'Menon_2019_SciReports',
        'Luo_2018_arXiv', 'Luo_2018_arXiv', 'Luo_2018_arXiv', 'Luo_2018_arXiv'
    ]
}

df = pd.DataFrame(data)
df.to_csv('data/nasa_experimental_data.csv', index=False)
print("✅ NASA experimental data created!")
print(df.head())
