"""
Configuración y utilidades del proyecto PINN.
"""

import matplotlib.pyplot as plt
import numpy as np

# Configuración de matplotlib para evitar problemas de encoding
plt.rcParams['font.family'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['axes.unicode_minus'] = False

def setup_matplotlib():
    """Configurar matplotlib para visualizaciones."""
    plt.style.use('default')
    plt.rcParams['figure.dpi'] = 100
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.grid'] = True
    plt.rcParams['grid.alpha'] = 0.3

def print_header(title, width=70):
    """Imprimir encabezado formateado."""
    print("=" * width)
    print(title.center(width))
    print("=" * width)

def print_section(title, width=50):
    """Imprimir sección formateada."""
    print("\\n" + "-" * width)
    print(title)
    print("-" * width)

def compare_models_summary(results):
    """
    Imprimir resumen de comparación de modelos.
    
    Args:
        results (dict): Resultados de evaluación
    """
    print_section("RESUMEN DE COMPARACION")
    
    if 'standard' in results and 'pinn' in results:
        mse_std = results['standard']['mse']
        mse_pinn = results['pinn']['mse']
        mae_std = results['standard']['mae']
        mae_pinn = results['pinn']['mae']
        
        print(f"Red Estandar:")
        print(f"  MSE: {mse_std:.2e}")
        print(f"  MAE: {mae_std:.2e}")
        
        print(f"\\nPINN:")
        print(f"  MSE: {mse_pinn:.2e}")
        print(f"  MAE: {mae_pinn:.2e}")
        
        print(f"\\nMejoras de PINN:")
        print(f"  MSE: {mse_std/mse_pinn:.1f}x mejor")
        print(f"  MAE: {mae_std/mae_pinn:.1f}x mejor")

# Parámetros por defecto del proyecto
DEFAULT_CONFIG = {
    'physics': {
        'g': 9.81,
        'L': 1.0,
        'theta0': 0.2
    },
    'data': {
        'n_train': 25,
        't_train_max': 1.5,
        'n_test': 300,
        't_test_max': 3.0,
        'noise_level': 0.02
    },
    'model': {
        'hidden_layers': [64, 64, 64],
        'activation': 'tanh',
        'learning_rate': 0.001
    },
    'training': {
        'epochs_standard': 1000,
        'epochs_pinn': 1500,
        'lambda_data': 1.0,
        'lambda_physics': 0.1  # Optimizado para mejor balance
    }
}

def get_config():
    """Obtener configuración por defecto."""
    return DEFAULT_CONFIG.copy()

if __name__ == "__main__":
    setup_matplotlib()
    config = get_config()
    print("Configuracion del proyecto:")
    for section, params in config.items():
        print(f"\\n{section.upper()}:")
        for key, value in params.items():
            print(f"  {key}: {value}")