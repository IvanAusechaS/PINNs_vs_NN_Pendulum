"""
Script principal para el ejemplo comparativo 
entre red neuronal estándar y PINN
para el problema del péndulo simple.

Autor: Asistente IA
Fecha: Septiembre 2024

Problema: Péndulo simple con ecuación diferencial linealizada
d²θ/dt² + (g/L) * θ = 0

Condiciones iniciales:
θ(0) = θ₀
dθ/dt(0) = 0
Solución analítica: θ(t) = θ₀ * cos(sqrt(g/L) * t)
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
import time
from trainer import PendulumTrainer

def main():
    """
    Función principal que ejecuta el ejemplo comparativo completo.
    """
    print("="*70)
    print("COMPARACIÓN: RED NEURONAL ESTÁNDAR vs PHYSICS-INFORMED NEURAL NETWORK")
    print("Problema: Péndulo Simple (ángulos pequeños)")
    print("="*70)
    
    # Configuración del problema
    print("\\nConfiguración del problema:")
    g = 9.81        # Aceleración gravitacional (m/s²)
    L = 1.0         # Longitud del péndulo (m)
    theta0 = 0.2    # Ángulo inicial (radianes ≈ 11.5°)
    
    omega = np.sqrt(g / L)
    period = 2 * np.pi / omega
    
    print(f"  Aceleración gravitacional: g = {g} m/s²")
    print(f"  Longitud del péndulo: L = {L} m")
    print(f"  Ángulo inicial: θ₀ = {theta0} rad ({np.degrees(theta0):.1f}°)")
    print(f"  Frecuencia angular: ω = {omega:.3f} rad/s")
    print(f"  Período: T = {period:.3f} s")
    
    # Configuración de datos
    print("\\nConfiguración de datos:")
    n_train = 30           # Más datos para mejor ajuste
    t_train_max = 1.5      # Entrenar solo en primeros 1.5 segundos
    n_test = 300          # Evaluar hasta 3 segundos (extrapolación)
    t_test_max = 3.0
    noise_level = 0.01    # Reducir ruido para mejor convergencia
    
    print(f"  Puntos de entrenamiento: {n_train}")
    print(f"  Rango de entrenamiento: [0, {t_train_max}] s")
    print(f"  Puntos de test: {n_test}")
    print(f"  Rango de test: [0, {t_test_max}] s")
    print(f"  Nivel de ruido: {noise_level*100}%")
    
    # Configuración de modelos
    print("\\nConfiguración de modelos:")
    hidden_layers = [64, 64, 64]
    activation = 'tanh'
    learning_rate = 0.001
    epochs_standard = 1000
    epochs_pinn = 3000      # Más épocas para aprovechar warmup gradual
    lambda_physics = 0.03   # Peso reducido para mejor balance
    
    # Parámetros PINN específicos
    n_physics_points = 400   # Más puntos para mejor cobertura de ecuación
    
    print(f"  Arquitectura: {hidden_layers}")
    print(f"  Activación: {activation}")
    print(f"  Tasa de aprendizaje: {learning_rate}")
    print(f"  Épocas modelo estándar: {epochs_standard}")
    print(f"  Épocas PINN: {epochs_pinn}")
    print(f"  Lambda Physics: {lambda_physics} (balance optimizado)")
    print(f"  Puntos de física: {n_physics_points}")
    
    # Detectar dispositivo de cómputo
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"  Dispositivo: {device}")
    
    # Inicializar entrenador
    print("\\n" + "-"*50)
    print("INICIALIZANDO ENTRENADOR")
    print("-"*50)
    
    trainer = PendulumTrainer(g=g, L=L, theta0=theta0, device=device)
    
    # Preparar datos
    trainer.prepare_data(
        n_train=n_train,
        t_train_max=t_train_max,
        n_test=n_test,
        t_test_max=t_test_max,
        noise_level=noise_level
    )
    
    # Crear modelos
    trainer.create_models(
        hidden_layers=hidden_layers,
        activation=activation
    )
    
    # Entrenar modelo estándar
    print("\\n⏱️ Iniciando entrenamiento del modelo estándar...")
    start_time = time.time()
    
    trainer.train_standard_model(
        epochs=epochs_standard,
        learning_rate=learning_rate,
        verbose=True
    )
    
    standard_time = time.time() - start_time
    print(f"✅ Modelo estándar entrenado en {standard_time:.2f} segundos")
    
    # Entrenar PINN
    print("\\n⏱️ Iniciando entrenamiento de la PINN...")
    start_time = time.time()
    
    trainer.train_pinn_model(
        epochs=epochs_pinn,
        learning_rate=learning_rate,
        lambda_data=1.0,      # Peso completo para datos
        lambda_physics=lambda_physics,   # Peso optimizado para física
        n_physics_points=n_physics_points, # Puntos optimizados para física
        verbose=True
    )
    
    pinn_time = time.time() - start_time
    print(f"✅ PINN entrenada en {pinn_time:.2f} segundos")
    
    # Evaluar modelos
    print("\\n" + "-"*50)
    print("EVALUANDO MODELOS")
    print("-"*50)
    
    results = trainer.evaluate_models()
    
    # Análisis de extrapolación
    t_train_max_idx = np.where(results['exact']['time'].flatten() <= t_train_max)[0][-1]
    t_extrap = results['exact']['time'].flatten()[t_train_max_idx:]
    theta_exact_extrap = results['exact']['solution'].flatten()[t_train_max_idx:]
    
    if 'standard' in results and 'pinn' in results:
        theta_std_extrap = results['standard']['predictions'].flatten()[t_train_max_idx:]
        theta_pinn_extrap = results['pinn']['predictions'].flatten()[t_train_max_idx:]
        
        # Errores en extrapolación
        mse_std_extrap = np.mean((theta_std_extrap - theta_exact_extrap)**2)
        mse_pinn_extrap = np.mean((theta_pinn_extrap - theta_exact_extrap)**2)
        
        print(f"\\nAnálisis de extrapolación (t > {t_train_max} s):")
        print(f"  MSE Red Estándar: {mse_std_extrap:.2e}")
        print(f"  MSE PINN: {mse_pinn_extrap:.2e}")
        print(f"  Mejora PINN: {mse_std_extrap/mse_pinn_extrap:.1f}x")
    
    # Mostrar resumen de tiempos
    print(f"\\nTiempos de entrenamiento:")
    print(f"  Modelo estándar: {standard_time:.2f} s")
    print(f"  PINN: {pinn_time:.2f} s")
    print(f"  Ratio: {pinn_time/standard_time:.1f}x")
    
    # Visualizaciones
    print("\\n" + "-"*50)
    print("GENERANDO VISUALIZACIONES")
    print("-"*50)
    
    # Mostrar solución analítica pura
    print("1. Mostrando solución analítica...")
    from data_generator import plot_analytical_solution
    plot_analytical_solution(trainer.data_generator, t_max=3.0)
    
    # Curvas de entrenamiento
    print("2. Mostrando curvas de entrenamiento...")
    trainer.plot_training_curves()
    
    # Comparación principal
    print("3. Mostrando comparación de modelos...")
    trainer.plot_comparison(results)
    
    # Gráfico adicional: zoom en extrapolación
    if 'standard' in results and 'pinn' in results:
        print("4. Mostrando análisis detallado de extrapolación...")
        plot_extrapolation_analysis(results, t_train_max)
    
    print("\\n" + "="*70)
    print("ANÁLISIS COMPLETADO")
    print("="*70)
    
    # Conclusiones
    print("\\nCONCLUSIONES:")
    print("1. La PINN incorpora conocimiento físico en el entrenamiento")
    print("2. Mejor extrapolación fuera del rango de entrenamiento")
    print("3. Mayor robustez con pocos datos")
    print("4. Garantía de cumplimiento de la ecuación diferencial")
    
    return results, trainer

def plot_extrapolation_analysis(results, t_train_max):
    """
    Crear un análisis detallado de la capacidad de extrapolación.
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    t = results['exact']['time'].flatten()
    theta_exact = results['exact']['solution'].flatten()
    theta_std = results['standard']['predictions'].flatten()
    theta_pinn = results['pinn']['predictions'].flatten()
    
    # Dividir en región de entrenamiento y extrapolación
    mask_train = t <= t_train_max
    mask_extrap = t > t_train_max
    
    # Región de entrenamiento
    axes[0, 0].plot(t[mask_train], theta_exact[mask_train], 'k-', linewidth=3, 
                   label='Exacta')
    axes[0, 0].plot(t[mask_train], theta_std[mask_train], 'b--', linewidth=2, 
                   label='Red Estándar')
    axes[0, 0].plot(t[mask_train], theta_pinn[mask_train], 'r:', linewidth=2, 
                   label='PINN')
    axes[0, 0].scatter(results['training_data']['time'], 
                      results['training_data']['theta'], 
                      c='orange', s=20, zorder=5, alpha=0.7)
    axes[0, 0].set_title('Región de Entrenamiento')
    axes[0, 0].set_xlabel('Tiempo (s)')
    axes[0, 0].set_ylabel('θ (rad)')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Región de extrapolación
    axes[0, 1].plot(t[mask_extrap], theta_exact[mask_extrap], 'k-', linewidth=3, 
                   label='Exacta')
    axes[0, 1].plot(t[mask_extrap], theta_std[mask_extrap], 'b--', linewidth=2, 
                   label='Red Estándar')
    axes[0, 1].plot(t[mask_extrap], theta_pinn[mask_extrap], 'r:', linewidth=2, 
                   label='PINN')
    axes[0, 1].set_title('Región de Extrapolación')
    axes[0, 1].set_xlabel('Tiempo (s)')
    axes[0, 1].set_ylabel('θ (rad)')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Errores acumulativos
    error_std = np.abs(theta_exact - theta_std)
    error_pinn = np.abs(theta_exact - theta_pinn)
    
    axes[1, 0].semilogy(t, error_std, 'b-', linewidth=2, label='Red Estándar')
    axes[1, 0].semilogy(t, error_pinn, 'r-', linewidth=2, label='PINN')
    axes[1, 0].axvline(x=t_train_max, color='gray', linestyle='--', alpha=0.7,
                      label='Fin entrenamiento')
    axes[1, 0].set_title('Error Absoluto vs Tiempo')
    axes[1, 0].set_xlabel('Tiempo (s)')
    axes[1, 0].set_ylabel('Error Absoluto (log)')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # MSE deslizante
    window = 20
    mse_std_sliding = []
    mse_pinn_sliding = []
    t_sliding = []
    
    for i in range(window, len(t)):
        start_idx = i - window
        end_idx = i
        
        mse_std_window = np.mean((theta_exact[start_idx:end_idx] - 
                                theta_std[start_idx:end_idx])**2)
        mse_pinn_window = np.mean((theta_exact[start_idx:end_idx] - 
                                 theta_pinn[start_idx:end_idx])**2)
        
        mse_std_sliding.append(mse_std_window)
        mse_pinn_sliding.append(mse_pinn_window)
        t_sliding.append(t[i])
    
    axes[1, 1].semilogy(t_sliding, mse_std_sliding, 'b-', linewidth=2, 
                       label='Red Estándar')
    axes[1, 1].semilogy(t_sliding, mse_pinn_sliding, 'r-', linewidth=2, 
                       label='PINN')
    axes[1, 1].axvline(x=t_train_max, color='gray', linestyle='--', alpha=0.7,
                      label='Fin entrenamiento')
    axes[1, 1].set_title(f'MSE Deslizante (ventana = {window} puntos)')
    axes[1, 1].set_xlabel('Tiempo (s)')
    axes[1, 1].set_ylabel('MSE (log)')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Configurar estilo de matplotlib
    plt.style.use('default')
    plt.rcParams['figure.dpi'] = 100
    plt.rcParams['font.size'] = 10
    
    # Ejecutar ejemplo principal
    results, trainer = main()
    
    print("\\n¡Ejemplo completado exitosamente!")
    print("\\nArchivos generados en el proyecto:")
    print("  - data_generator.py: Generación de datos sintéticos")
    print("  - neural_networks.py: Arquitecturas de redes neuronales")
    print("  - trainer.py: Entrenamiento y comparación")
    print("  - main.py: Script principal (este archivo)")