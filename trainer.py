"""
Módulo de entrenamiento para comparar redes neuronales estándar vs PINN.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from data_generator import PendulumDataGenerator
from neural_networks import PendulumMLP, StandardNN, PINN

class PendulumTrainer:
    """
    Clase principal para entrenar y comparar modelos estándar vs PINN.
    """
    
    def __init__(self, g=9.81, L=1.0, theta0=0.2, device='cpu'):
        """
        Inicializar el entrenador.
        
        Args:
            g (float): Aceleración gravitacional
            L (float): Longitud del péndulo
            theta0 (float): Ángulo inicial
            device (str): Dispositivo de cómputo
        """
        self.g = g
        self.L = L
        self.theta0 = theta0
        self.device = device
        
        # Generador de datos
        self.data_generator = PendulumDataGenerator(g=g, L=L, theta0=theta0)
        
        # Modelos
        self.standard_model = None
        self.pinn_model = None
        
        # Entrenadores
        self.standard_trainer = None
        self.pinn_trainer = None
        
        # Datos
        self.t_train = None
        self.theta_train = None
        self.t_test = None
        self.theta_test = None
    
    def prepare_data(self, n_train=50, t_train_max=2.0, n_test=200, 
                    t_test_max=3.0, noise_level=0.01):
        """
        Preparar datos de entrenamiento y test.
        
        Args:
            n_train (int): Número de puntos de entrenamiento
            t_train_max (float): Tiempo máximo de entrenamiento
            n_test (int): Número de puntos de test
            t_test_max (float): Tiempo máximo de test
            noise_level (float): Nivel de ruido en datos de entrenamiento
        """
        print("Preparando datos...")
        
        # Datos de entrenamiento (con ruido opcional)
        t_train_np, theta_train_np = self.data_generator.generate_training_data(
            n_points=n_train, t_max=t_train_max, noise_level=noise_level)
        
        # Datos de test (sin ruido)
        t_test_np, theta_test_np = self.data_generator.generate_test_data(
            n_points=n_test, t_max=t_test_max)
        
        # Convertir a tensores de PyTorch
        self.t_train, self.theta_train = self.data_generator.to_torch_tensors(
            t_train_np, theta_train_np)
        self.t_test, self.theta_test = self.data_generator.to_torch_tensors(
            t_test_np, theta_test_np)
        
        print(f"Datos de entrenamiento: {len(self.t_train)} puntos (t en [0, {t_train_max}])")
        print(f"Datos de test: {len(self.t_test)} puntos (t en [0, {t_test_max}])")
        print(f"Nivel de ruido: {noise_level}")
    
    def create_models(self, hidden_layers=[50, 50, 50], activation='tanh'):
        """
        Crear los modelos de red neuronal.
        
        Args:
            hidden_layers (list): Arquitectura de capas ocultas
            activation (str): Función de activación
        """
        print("Creando modelos...")
        
        # Modelo para red estándar
        self.standard_model = PendulumMLP(
            hidden_layers=hidden_layers, 
            activation=activation
        )
        
        # Modelo para PINN (misma arquitectura)
        self.pinn_model = PendulumMLP(
            hidden_layers=hidden_layers, 
            activation=activation
        )
        
        n_params_std = sum(p.numel() for p in self.standard_model.parameters())
        n_params_pinn = sum(p.numel() for p in self.pinn_model.parameters())
        
        print(f"Modelo estándar: {n_params_std} parámetros")
        print(f"Modelo PINN: {n_params_pinn} parámetros")
    
    def train_standard_model(self, epochs=1000, learning_rate=0.001, 
                           batch_size=None, verbose=True):
        """
        Entrenar el modelo estándar (solo ajuste de datos).
        
        Args:
            epochs (int): Número de épocas
            learning_rate (float): Tasa de aprendizaje
            batch_size (int): Tamaño del batch
            verbose (bool): Mostrar progreso
        """
        print("\\n" + "="*50)
        print("ENTRENANDO MODELO ESTÁNDAR")
        print("="*50)
        
        # Crear entrenador
        self.standard_trainer = StandardNN(
            model=self.standard_model,
            learning_rate=learning_rate,
            device=self.device
        )
        
        # Entrenar
        self.standard_trainer.train(
            t_train=self.t_train,
            theta_train=self.theta_train,
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose
        )
        
        print(f"Entrenamiento completado. Pérdida final: {self.standard_trainer.losses[-1]:.6f}")
    
    def train_pinn_model(self, epochs=1000, learning_rate=0.001, 
                        lambda_data=1.0, lambda_physics=0.1,
                        n_physics_points=100, batch_size=None, verbose=True):
        """
        Entrenar el modelo PINN.
        
        Args:
            epochs (int): Número de épocas
            learning_rate (float): Tasa de aprendizaje
            lambda_data (float): Peso para pérdida de datos
            lambda_physics (float): Peso para pérdida de física (reducido por defecto)
            n_physics_points (int): Puntos para evaluar física
            batch_size (int): Tamaño del batch
            verbose (bool): Mostrar progreso
        """
        print("\\n" + "="*50)
        print("ENTRENANDO MODELO PINN")
        print("="*50)
        
        # Crear entrenador PINN
        self.pinn_trainer = PINN(
            model=self.pinn_model,
            g=self.g,
            L=self.L,
            learning_rate=learning_rate,
            lambda_data=lambda_data,
            lambda_physics=lambda_physics,
            device=self.device
        )
        
        # Generar puntos para evaluar física (distribuidos en el dominio)
        t_physics_np = np.linspace(0, self.t_test[-1].item(), n_physics_points)
        t_physics = torch.tensor(
            t_physics_np, dtype=torch.float32, requires_grad=True
        ).reshape(-1, 1)
        
        # Entrenar
        self.pinn_trainer.train(
            t_train=self.t_train,
            theta_train=self.theta_train,
            t_physics=t_physics,
            epochs=epochs,
            batch_size=batch_size,
            verbose=verbose,
            theta0=self.theta0,
            warmup_epochs=min(500, epochs//5)
        )
        
        print(f"Entrenamiento completado.")
        print(f"Pérdida total final: {self.pinn_trainer.losses[-1]:.6f}")
        print(f"Pérdida de datos final: {self.pinn_trainer.data_losses[-1]:.6f}")
        print(f"Pérdida de física final: {self.pinn_trainer.physics_losses[-1]:.6f}")
        print(f"Pérdida IC final: {self.pinn_trainer.ic_losses[-1]:.6f}")
    
    def evaluate_models(self):
        """
        Evaluar ambos modelos en datos de test.
        
        Returns:
            dict: Métricas de evaluación
        """
        print("\\n" + "="*50)
        print("EVALUANDO MODELOS")
        print("="*50)
        
        results = {}
        
        # Predicciones del modelo estándar
        if self.standard_trainer is not None:
            theta_pred_std = self.standard_trainer.predict(self.t_test)
            mse_std = torch.mean((theta_pred_std - self.theta_test)**2).item()
            mae_std = torch.mean(torch.abs(theta_pred_std - self.theta_test)).item()
            
            results['standard'] = {
                'predictions': theta_pred_std.detach().cpu().numpy(),
                'mse': mse_std,
                'mae': mae_std
            }
            
            print(f"Modelo Estándar - MSE: {mse_std:.6f}, MAE: {mae_std:.6f}")
        
        # Predicciones del modelo PINN
        if self.pinn_trainer is not None:
            theta_pred_pinn = self.pinn_trainer.predict(self.t_test)
            mse_pinn = torch.mean((theta_pred_pinn - self.theta_test)**2).item()
            mae_pinn = torch.mean(torch.abs(theta_pred_pinn - self.theta_test)).item()
            
            results['pinn'] = {
                'predictions': theta_pred_pinn.detach().cpu().numpy(),
                'mse': mse_pinn,
                'mae': mae_pinn
            }
            
            print(f"Modelo PINN - MSE: {mse_pinn:.6f}, MAE: {mae_pinn:.6f}")
        
        # Solución exacta
        theta_exact = self.theta_test.detach().cpu().numpy()
        results['exact'] = {
            'solution': theta_exact,
            'time': self.t_test.detach().cpu().numpy()
        }
        
        # Datos de entrenamiento
        results['training_data'] = {
            'time': self.t_train.detach().cpu().numpy(),
            'theta': self.theta_train.detach().cpu().numpy()
        }
        
        return results
    
    def plot_training_curves(self):
        """
        Graficar curvas de entrenamiento.
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Pérdida del modelo estándar
        if self.standard_trainer is not None:
            axes[0].semilogy(self.standard_trainer.losses, 'b-', linewidth=2, 
                           label='Modelo Estándar')
            axes[0].set_title('Curva de Entrenamiento - Modelo Estándar')
            axes[0].set_xlabel('Época')
            axes[0].set_ylabel('Pérdida (log)')
            axes[0].grid(True, alpha=0.3)
            axes[0].legend()
        
        # Pérdidas de la PINN
        if self.pinn_trainer is not None:
            axes[1].semilogy(self.pinn_trainer.losses, 'r-', linewidth=2, 
                           label='Pérdida Total')
            axes[1].semilogy(self.pinn_trainer.data_losses, 'g--', linewidth=2, 
                           label='Pérdida de Datos')
            axes[1].semilogy(self.pinn_trainer.physics_losses, 'm:', linewidth=2, 
                           label='Pérdida de Física')
            if hasattr(self.pinn_trainer, 'ic_losses') and len(self.pinn_trainer.ic_losses) > 0:
                axes[1].semilogy(self.pinn_trainer.ic_losses, 'c-.', linewidth=2, 
                               label='Pérdida IC')
            axes[1].set_title('Curvas de Entrenamiento - PINN')
            axes[1].set_xlabel('Época')
            axes[1].set_ylabel('Pérdida (log)')
            axes[1].grid(True, alpha=0.3)
            axes[1].legend()
        
        plt.tight_layout()
        plt.show()
    
    def plot_comparison(self, results):
        """
        Crear gráfico comparativo de los resultados.
        
        Args:
            results (dict): Resultados de la evaluación
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        t_test = results['exact']['time'].flatten()
        theta_exact = results['exact']['solution'].flatten()
        t_train = results['training_data']['time'].flatten()
        theta_train = results['training_data']['theta'].flatten()
        
        # Gráfico principal de comparación
        axes[0, 0].plot(t_test, theta_exact, 'k-', linewidth=3, 
                       label='Solución Exacta', alpha=0.8)
        axes[0, 0].scatter(t_train, theta_train, c='orange', s=30, 
                          label='Datos de Entrenamiento', zorder=5)
        
        if 'standard' in results:
            theta_pred_std = results['standard']['predictions'].flatten()
            axes[0, 0].plot(t_test, theta_pred_std, 'b--', linewidth=2, 
                           label='Red Estándar')
        
        if 'pinn' in results:
            theta_pred_pinn = results['pinn']['predictions'].flatten()
            axes[0, 0].plot(t_test, theta_pred_pinn, 'r:', linewidth=2, 
                           label='PINN')
        
        axes[0, 0].set_xlabel('Tiempo (s)')
        axes[0, 0].set_ylabel('θ (rad)')
        axes[0, 0].set_title('Comparación de Modelos')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Errores absolutos
        if 'standard' in results:
            error_std = np.abs(theta_exact - results['standard']['predictions'].flatten())
            axes[0, 1].plot(t_test, error_std, 'b-', linewidth=2, 
                           label='Error Red Estándar')
        
        if 'pinn' in results:
            error_pinn = np.abs(theta_exact - results['pinn']['predictions'].flatten())
            axes[0, 1].plot(t_test, error_pinn, 'r-', linewidth=2, 
                           label='Error PINN')
        
        axes[0, 1].set_xlabel('Tiempo (s)')
        axes[0, 1].set_ylabel('Error Absoluto')
        axes[0, 1].set_title('Errores Absolutos')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].set_yscale('log')
        
        # Zoom en región de extrapolación (si existe)
        t_train_max = t_train.max()
        mask_extrap = t_test > t_train_max
        
        if np.any(mask_extrap):
            t_extrap = t_test[mask_extrap]
            theta_exact_extrap = theta_exact[mask_extrap]
            
            axes[1, 0].plot(t_extrap, theta_exact_extrap, 'k-', linewidth=3, 
                           label='Solución Exacta')
            
            if 'standard' in results:
                theta_pred_std_extrap = results['standard']['predictions'].flatten()[mask_extrap]
                axes[1, 0].plot(t_extrap, theta_pred_std_extrap, 'b--', linewidth=2, 
                               label='Red Estándar')
            
            if 'pinn' in results:
                theta_pred_pinn_extrap = results['pinn']['predictions'].flatten()[mask_extrap]
                axes[1, 0].plot(t_extrap, theta_pred_pinn_extrap, 'r:', linewidth=2, 
                               label='PINN')
            
            axes[1, 0].axvline(x=t_train_max, color='gray', linestyle='--', alpha=0.7,
                              label='Fin entrenamiento')
            axes[1, 0].set_xlabel('Tiempo (s)')
            axes[1, 0].set_ylabel('θ (rad)')
            axes[1, 0].set_title('Extrapolación (fuera de datos de entrenamiento)')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # Resumen de métricas
        axes[1, 1].axis('off')
        metrics_text = "MÉTRICAS DE EVALUACIÓN\\n\\n"
        
        if 'standard' in results:
            metrics_text += f"Red Estándar:\\n"
            metrics_text += f"  MSE: {results['standard']['mse']:.2e}\\n"
            metrics_text += f"  MAE: {results['standard']['mae']:.2e}\\n\\n"
        
        if 'pinn' in results:
            metrics_text += f"PINN:\\n"
            metrics_text += f"  MSE: {results['pinn']['mse']:.2e}\\n"
            metrics_text += f"  MAE: {results['pinn']['mae']:.2e}\\n\\n"
        
        # Parámetros del problema
        metrics_text += f"PARAMETROS:\\n"
        metrics_text += f"  g = {self.g} m/s^2\\n"
        metrics_text += f"  L = {self.L} m\\n"
        metrics_text += f"  theta_0 = {self.theta0} rad\\n"
        metrics_text += f"  omega = {self.data_generator.omega:.3f} rad/s\\n"
        metrics_text += f"  T = {2*np.pi/self.data_generator.omega:.3f} s"
        
        axes[1, 1].text(0.1, 0.9, metrics_text, transform=axes[1, 1].transAxes,
                        fontsize=11, verticalalignment='top', fontfamily='monospace')
        
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    # Ejemplo de uso completo
    print("Inicializando entrenador...")
    trainer = PendulumTrainer(g=9.81, L=1.0, theta0=0.2)
    
    # Preparar datos
    trainer.prepare_data(n_train=30, t_train_max=1.5, n_test=300, t_test_max=3.0, noise_level=0.01)
    
    # Crear modelos
    trainer.create_models(hidden_layers=[50, 50, 50], activation='tanh')
    
    # Entrenar modelo estándar
    trainer.train_standard_model(epochs=500, learning_rate=0.001)
    
    # Entrenar PINN
    trainer.train_pinn_model(epochs=1000, learning_rate=0.001, 
                           lambda_data=1.0, lambda_physics=1.0)
    
    # Evaluar y comparar
    results = trainer.evaluate_models()
    trainer.plot_training_curves()
    trainer.plot_comparison(results)