"""
Test simple para verificar que todos los módulos funcionan correctamente.
"""

import torch
import numpy as np
from config import setup_matplotlib, print_header

def test_data_generator():
    """Test del generador de datos."""
    print("Probando generador de datos...")
    
    from data_generator import PendulumDataGenerator
    
    generator = PendulumDataGenerator()
    t_train, theta_train = generator.generate_training_data(n_points=10)
    
    assert len(t_train) == 10
    assert len(theta_train) == 10
    print("  ✓ Generador de datos funciona")

def test_neural_networks():
    """Test de las redes neuronales."""
    print("Probando redes neuronales...")
    
    from neural_networks import PendulumMLP, StandardNN, PINN
    
    # Test modelo
    model = PendulumMLP([20, 20])
    t_test = torch.randn(5, 1)
    output = model(t_test)
    assert output.shape == (5, 1)
    print("  ✓ Modelo MLP funciona")
    
    # Test derivatives
    t_test.requires_grad_(True)
    theta, theta_t, theta_tt = model.compute_derivatives(t_test)
    assert theta.shape == theta_t.shape == theta_tt.shape
    print("  ✓ Calculo de derivadas funciona")

def test_training():
    """Test básico de entrenamiento."""
    print("Probando entrenamiento...")
    
    from trainer import PendulumTrainer
    
    trainer = PendulumTrainer()
    trainer.prepare_data(n_train=5, n_test=10, t_train_max=0.5, t_test_max=1.0)
    trainer.create_models(hidden_layers=[10, 10])
    
    # Test entrenamiento rápido
    trainer.train_standard_model(epochs=5, verbose=False)
    trainer.train_pinn_model(epochs=5, verbose=False)
    
    results = trainer.evaluate_models()
    assert 'standard' in results
    assert 'pinn' in results
    print("  ✓ Entrenamiento funciona")

def run_all_tests():
    """Ejecutar todos los tests."""
    setup_matplotlib()
    print_header("TESTS DEL PROYECTO PINN")
    
    try:
        test_data_generator()
        test_neural_networks() 
        test_training()
        
        print("\\n" + "="*50)
        print("TODOS LOS TESTS PASARON EXITOSAMENTE")
        print("="*50)
        
        print("\\nEl proyecto está listo para usar!")
        print("\\nEjecuta:")
        print("  python main.py      # Ejemplo completo")
        print("  python demo.py      # Demo rápido")
        
    except Exception as e:
        print(f"\\n❌ ERROR EN TESTS: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run_all_tests()