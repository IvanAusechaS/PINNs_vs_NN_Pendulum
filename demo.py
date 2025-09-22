"""
Demo rápido del ejemplo comparativo PINN vs Red Estándar.
Versión simplificada para demostración rápida.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import time
from trainer import PendulumTrainer

def quick_demo():
    """
    Demostración rápida con menos épocas y visualización básica.
    """
    print("DEMO RAPIDO: PINN vs Red Estandar")
    print("="*50)
    
    # Configuración simplificada
    trainer = PendulumTrainer(g=9.81, L=1.0, theta0=0.2)
    
    # Preparar datos (menos puntos para demo rápida)
    trainer.prepare_data(
        n_train=20,
        t_train_max=1.0,
        n_test=200,
        t_test_max=2.5,
        noise_level=0.01
    )
    
    # Crear modelos más pequeños
    trainer.create_models(
        hidden_layers=[32, 32],
        activation='tanh'
    )
    
    print("\\nEntrenando modelos...")
    
    # Entrenar modelo estándar (pocas épocas)
    start_time = time.time()
    trainer.train_standard_model(epochs=300, verbose=False)
    std_time = time.time() - start_time
    
    # Entrenar PINN (pocas épocas)
    start_time = time.time()
    trainer.train_pinn_model(epochs=500, lambda_physics=0.1, verbose=False)
    pinn_time = time.time() - start_time
    
    print(f"Tiempo estandar: {std_time:.2f}s")
    print(f"Tiempo PINN: {pinn_time:.2f}s")
    
    # Evaluar
    results = trainer.evaluate_models()
    
    # Mostrar resultados
    print("\\nRESULTADOS:")
    print(f"Red Estandar - MSE: {results['standard']['mse']:.2e}")
    print(f"PINN - MSE: {results['pinn']['mse']:.2e}")
    print(f"Mejora PINN: {results['standard']['mse']/results['pinn']['mse']:.1f}x")
    
    # Gráfico simple
    t = results['exact']['time'].flatten()
    theta_exact = results['exact']['solution'].flatten()
    theta_std = results['standard']['predictions'].flatten()
    theta_pinn = results['pinn']['predictions'].flatten()
    
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(t, theta_exact, 'k-', linewidth=3, label='Solucion Exacta')
    plt.plot(t, theta_std, 'b--', linewidth=2, label='Red Estandar')
    plt.plot(t, theta_pinn, 'r:', linewidth=2, label='PINN')
    plt.scatter(results['training_data']['time'], 
               results['training_data']['theta'], 
               c='orange', s=30, zorder=5, label='Datos Entrenamiento')
    plt.axvline(x=1.0, color='gray', linestyle='--', alpha=0.5, label='Fin entrenamiento')
    plt.xlabel('Tiempo (s)')
    plt.ylabel('theta (rad)')
    plt.title('Comparacion de Modelos')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    error_std = np.abs(theta_exact - theta_std)
    error_pinn = np.abs(theta_exact - theta_pinn)
    plt.semilogy(t, error_std, 'b-', linewidth=2, label='Error Red Estandar')
    plt.semilogy(t, error_pinn, 'r-', linewidth=2, label='Error PINN')
    plt.axvline(x=1.0, color='gray', linestyle='--', alpha=0.5, label='Fin entrenamiento')
    plt.xlabel('Tiempo (s)')
    plt.ylabel('Error Absoluto (log)')
    plt.title('Errores')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print("\\nDemo completado!")
    return results

def show_physics_residual():
    """
    Mostrar cómo la PINN cumple la ecuación física.
    """
    print("\\n🔬 ANÁLISIS DEL RESIDUO FÍSICO")
    print("="*40)
    
    # Crear modelo simple
    from neural_networks import PendulumMLP, PINN
    from data_generator import PendulumDataGenerator
    
    model = PendulumMLP([32, 32])
    pinn = PINN(model, g=9.81, L=1.0)
    
    # Datos de ejemplo
    generator = PendulumDataGenerator()
    t_train, theta_train = generator.generate_training_data(n_points=20)
    t_train_tensor, theta_train_tensor = generator.to_torch_tensors(t_train, theta_train)
    
    # Puntos para evaluar física
    t_physics = torch.linspace(0, 2, 100, requires_grad=True).reshape(-1, 1)
    
    print("Entrenando PINN por 200 épocas...")
    pinn.train(t_train_tensor, theta_train_tensor, t_physics, epochs=200, verbose=False)
    
    # Evaluar residuo
    pinn.model.eval()
    with torch.no_grad():
        t_test = torch.linspace(0, 2, 100, requires_grad=True).reshape(-1, 1)
        theta, theta_t, theta_tt = pinn.model.compute_derivatives(t_test)
        
        # Calcular residuo: d²θ/dt² + (g/L) * θ
        residual = theta_tt + (pinn.g / pinn.L) * theta
        
        # Solución exacta
        t_np = t_test.detach().numpy().flatten()
        theta_exact = generator.analytical_solution(t_np)
        
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(t_np, theta_exact, 'k-', linewidth=3, label='Solución Exacta')
    plt.plot(t_np, theta.detach().numpy(), 'r:', linewidth=2, label='PINN')
    plt.xlabel('Tiempo (s)')
    plt.ylabel('θ (rad)')
    plt.title('PINN vs Solución Exacta')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.semilogy(t_np, np.abs(residual.detach().numpy()), 'g-', linewidth=2)
    plt.xlabel('Tiempo (s)')
    plt.ylabel('|Residuo de ED| (log)')
    plt.title('Cumplimiento de la Ecuación Física')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print(f"Residuo promedio: {torch.mean(torch.abs(residual)):.2e}")
    print("Un residuo pequeño indica que la PINN respeta la física!")

if __name__ == "__main__":
    print("Selecciona una opción:")
    print("1. Demo rápido completo")
    print("2. Análisis del residuo físico")
    print("3. Ambos")
    
    choice = input("\\nOpción (1/2/3): ").strip()
    
    if choice in ['1', '3']:
        results = quick_demo()
    
    if choice in ['2', '3']:
        show_physics_residual()
    
    print("\\n🎉 ¡Demostración completada!")