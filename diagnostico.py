"""
Script de diagnóstico para la PINN del péndulo.
Ayuda a identificar problemas en el entrenamiento.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from trainer import PendulumTrainer
from data_generator import PendulumDataGenerator

def diagnostic_test():
    """
    Test de diagnóstico completo para la PINN.
    """
    print("=== DIAGNOSTICO DE LA PINN ===")
    
    # Configuración simple
    trainer = PendulumTrainer(g=9.81, L=1.0, theta0=0.2)
    trainer.prepare_data(n_train=15, t_train_max=1.0, n_test=50, t_test_max=2.0, noise_level=0.01)
    trainer.create_models(hidden_layers=[32, 32])
    
    print("\\n1. VERIFICANDO DATOS DE ENTRENAMIENTO:")
    print(f"   Tiempo min: {trainer.t_train.min().item():.3f}")
    print(f"   Tiempo max: {trainer.t_train.max().item():.3f}")
    print(f"   Theta min: {trainer.theta_train.min().item():.3f}")
    print(f"   Theta max: {trainer.theta_train.max().item():.3f}")
    
    # Test con diferentes pesos
    physics_weights = [0.01, 0.1, 0.5, 1.0]
    results = {}
    
    for lambda_phys in physics_weights:
        print(f"\\n2. PROBANDO LAMBDA_PHYSICS = {lambda_phys}")
        
        # Crear nuevo modelo para cada test
        trainer.create_models(hidden_layers=[32, 32])
        
        # Entrenar con parámetros específicos
        trainer.train_pinn_model(
            epochs=200,
            lambda_data=1.0,
            lambda_physics=lambda_phys,
            verbose=False
        )
        
        # Evaluar
        test_results = trainer.evaluate_models()
        pinn_preds = test_results['pinn']['predictions']
        
        results[lambda_phys] = {
            'predictions': pinn_preds,
            'mse': test_results['pinn']['mse'],
            'mean_pred': np.mean(pinn_preds),
            'std_pred': np.std(pinn_preds),
            'final_data_loss': trainer.pinn_trainer.data_losses[-1],
            'final_physics_loss': trainer.pinn_trainer.physics_losses[-1]
        }
        
        print(f"   MSE: {results[lambda_phys]['mse']:.2e}")
        print(f"   Media predicciones: {results[lambda_phys]['mean_pred']:.3f}")
        print(f"   Std predicciones: {results[lambda_phys]['std_pred']:.3f}")
        print(f"   Pérdida datos final: {results[lambda_phys]['final_data_loss']:.2e}")
        print(f"   Pérdida física final: {results[lambda_phys]['final_physics_loss']:.2e}")
    
    # Visualización de diagnóstico
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Solución exacta
    t_test = trainer.t_test.detach().numpy().flatten()
    theta_exact = trainer.theta_test.detach().numpy().flatten()
    t_train = trainer.t_train.detach().numpy().flatten()
    theta_train = trainer.theta_train.detach().numpy().flatten()
    
    # Gráfico 1: Comparación de predicciones
    axes[0, 0].plot(t_test, theta_exact, 'k-', linewidth=3, label='Exacta')
    axes[0, 0].scatter(t_train, theta_train, c='orange', s=30, label='Datos entreno')
    
    colors = ['blue', 'red', 'green', 'purple']
    for i, (lambda_phys, color) in enumerate(zip(physics_weights, colors)):
        preds = results[lambda_phys]['predictions'].flatten()
        axes[0, 0].plot(t_test, preds, '--', color=color, linewidth=2, 
                       label=f'PINN λ_phys={lambda_phys}')
    
    axes[0, 0].set_xlabel('Tiempo (s)')
    axes[0, 0].set_ylabel('theta (rad)')
    axes[0, 0].set_title('Comparación de Predicciones PINN')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Gráfico 2: MSE vs Lambda Physics
    mse_values = [results[lp]['mse'] for lp in physics_weights]
    axes[0, 1].semilogx(physics_weights, mse_values, 'bo-', linewidth=2, markersize=8)
    axes[0, 1].set_xlabel('Lambda Physics')
    axes[0, 1].set_ylabel('MSE')
    axes[0, 1].set_title('MSE vs Peso de Física')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Gráfico 3: Estadísticas de predicciones
    mean_preds = [results[lp]['mean_pred'] for lp in physics_weights]
    std_preds = [results[lp]['std_pred'] for lp in physics_weights]
    
    axes[1, 0].semilogx(physics_weights, mean_preds, 'ro-', label='Media')
    axes[1, 0].semilogx(physics_weights, std_preds, 'go-', label='Desv. Std')
    axes[1, 0].axhline(y=np.mean(theta_exact), color='k', linestyle='--', alpha=0.5, label='Media exacta')
    axes[1, 0].axhline(y=np.std(theta_exact), color='gray', linestyle='--', alpha=0.5, label='Std exacta')
    axes[1, 0].set_xlabel('Lambda Physics')
    axes[1, 0].set_ylabel('Valor')
    axes[1, 0].set_title('Estadísticas de Predicciones')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Gráfico 4: Balance de pérdidas
    data_losses = [results[lp]['final_data_loss'] for lp in physics_weights]
    physics_losses = [results[lp]['final_physics_loss'] for lp in physics_weights]
    
    axes[1, 1].loglog(physics_weights, data_losses, 'bo-', label='Pérdida Datos')
    axes[1, 1].loglog(physics_weights, physics_losses, 'ro-', label='Pérdida Física')
    axes[1, 1].set_xlabel('Lambda Physics')
    axes[1, 1].set_ylabel('Pérdida Final')
    axes[1, 1].set_title('Balance de Pérdidas')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Recomendaciones
    print("\\n=== RECOMENDACIONES ===")
    best_lambda = min(physics_weights, key=lambda x: results[x]['mse'])
    print(f"Mejor lambda_physics: {best_lambda} (MSE: {results[best_lambda]['mse']:.2e})")
    
    # Verificar si hay predicciones cercanas a cero
    for lambda_phys in physics_weights:
        mean_pred = results[lambda_phys]['mean_pred']
        if abs(mean_pred) < 0.01:
            print(f"⚠️  ADVERTENCIA: Lambda {lambda_phys} produce predicciones ~0")
        elif results[lambda_phys]['mse'] < 0.01:
            print(f"✅ Lambda {lambda_phys} funciona bien")
    
    return results

def test_physics_residual():
    """
    Test específico del residuo de física.
    """
    print("\\n=== TEST DEL RESIDUO DE FISICA ===")
    
    from neural_networks import PendulumMLP, PINN
    
    # Crear modelo y PINN
    model = PendulumMLP([32, 32])
    pinn = PINN(model, g=9.81, L=1.0, lambda_physics=0.1)
    
    # Datos exactos (sin ruido)
    generator = PendulumDataGenerator(g=9.81, L=1.0, theta0=0.2)
    t_train, theta_train = generator.generate_training_data(n_points=10, noise_level=0.0)
    t_train_tensor, theta_train_tensor = generator.to_torch_tensors(t_train, theta_train)
    
    # Puntos para física
    t_physics = torch.linspace(0, 2, 50, requires_grad=True).reshape(-1, 1)
    
    print("Residuo antes del entrenamiento:")
    with torch.no_grad():
        initial_residual = pinn.physics_loss(t_physics)
        print(f"  Pérdida de física inicial: {initial_residual:.2e}")
    
    # Entrenar solo 50 épocas
    print("\\nEntrenando...")
    pinn.train(t_train_tensor, theta_train_tensor, t_physics, epochs=50, verbose=False)
    
    print("Residuo después del entrenamiento:")
    with torch.no_grad():
        final_residual = pinn.physics_loss(t_physics)
        print(f"  Pérdida de física final: {final_residual:.2e}")
        print(f"  Pérdida de datos final: {pinn.data_losses[-1]:.2e}")
        
        # Verificar predicciones
        t_test = torch.linspace(0, 2, 20).reshape(-1, 1)
        preds = pinn.model(t_test)
        print(f"  Rango de predicciones: [{preds.min():.3f}, {preds.max():.3f}]")

if __name__ == "__main__":
    # Configurar matplotlib sin mostrar ventanas
    import matplotlib
    matplotlib.use('Agg')  # Evita mostrar ventanas
    
    # Ejecutar diagnósticos
    diagnostic_test()
    test_physics_residual()
    
    print("\\nDiagnóstico completado. Revisa los resultados arriba.")