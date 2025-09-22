"""
Generador de datos sintéticos para el problema del péndulo simple.
Solución analítica: θ(t) = θ0 * cos(sqrt(g/L) * t)
"""

import numpy as np
import torch

class PendulumDataGenerator:
    def __init__(self, g=9.81, L=1.0, theta0=0.2):
        """
        Inicializar el generador de datos del péndulo.
        
        Args:
            g (float): Aceleración gravitacional (m/s²)
            L (float): Longitud del péndulo (m)
            theta0 (float): Ángulo inicial (radianes)
        """
        self.g = g
        self.L = L
        self.theta0 = theta0
        self.omega = np.sqrt(g / L)  # Frecuencia angular natural
    
    def analytical_solution(self, t):
        """
        Solución analítica del péndulo simple (ángulos pequeños).
        
        Args:
            t (array-like): Valores de tiempo
            
        Returns:
            array: Valores de θ(t)
        """
        return self.theta0 * np.cos(self.omega * t)
    
    def analytical_derivative(self, t):
        """
        Primera derivada de la solución analítica: dθ/dt
        
        Args:
            t (array-like): Valores de tiempo
            
        Returns:
            array: Valores de dθ/dt
        """
        return -self.theta0 * self.omega * np.sin(self.omega * t)
    
    def analytical_second_derivative(self, t):
        """
        Segunda derivada de la solución analítica: d²θ/dt²
        
        Args:
            t (array-like): Valores de tiempo
            
        Returns:
            array: Valores de d²θ/dt²
        """
        return -self.theta0 * self.omega**2 * np.cos(self.omega * t)
    
    def generate_training_data(self, n_points=100, t_max=2.0, noise_level=0.0):
        """
        Generar datos de entrenamiento.
        
        Args:
            n_points (int): Número de puntos de datos
            t_max (float): Tiempo máximo
            noise_level (float): Nivel de ruido a añadir
            
        Returns:
            tuple: (t, theta) como arrays de numpy
        """
        t = np.linspace(0, t_max, n_points)
        theta = self.analytical_solution(t)
        
        # Añadir ruido si se especifica
        if noise_level > 0:
            noise = np.random.normal(0, noise_level, theta.shape)
            theta += noise
            
        return t, theta
    
    def generate_test_data(self, n_points=200, t_max=3.0):
        """
        Generar datos de test (sin ruido).
        
        Args:
            n_points (int): Número de puntos de datos
            t_max (float): Tiempo máximo
            
        Returns:
            tuple: (t, theta) como arrays de numpy
        """
        t = np.linspace(0, t_max, n_points)
        theta = self.analytical_solution(t)
        return t, theta
    
    def to_torch_tensors(self, t, theta, requires_grad=False):
        """
        Convertir arrays de numpy a tensores de PyTorch.
        
        Args:
            t (array): Array de tiempo
            theta (array): Array de ángulos
            requires_grad (bool): Si requiere gradientes
            
        Returns:
            tuple: (t_tensor, theta_tensor)
        """
        t_tensor = torch.tensor(t, dtype=torch.float32, requires_grad=requires_grad).reshape(-1, 1)
        theta_tensor = torch.tensor(theta, dtype=torch.float32).reshape(-1, 1)
        return t_tensor, theta_tensor
    
    def physics_residual(self, t, theta, theta_tt):
        """
        Calcular el residuo de la ecuación diferencial.
        Ecuación: d²θ/dt² + (g/L) * θ = 0
        
        Args:
            t (array): Tiempo
            theta (array): Ángulo
            theta_tt (array): Segunda derivada del ángulo
            
        Returns:
            array: Residuo de la ecuación física
        """
        return theta_tt + (self.g / self.L) * theta

# Función de utilidad para visualizar los datos
def plot_analytical_solution(generator, t_max=3.0):
    """
    Visualizar la solución analítica del péndulo.
    """
    import matplotlib.pyplot as plt
    
    t = np.linspace(0, t_max, 300)
    theta = generator.analytical_solution(t)
    theta_dot = generator.analytical_derivative(t)
    theta_ddot = generator.analytical_second_derivative(t)
    
    fig, axes = plt.subplots(3, 1, figsize=(10, 8))
    
    axes[0].plot(t, theta, 'b-', linewidth=2, label='θ(t)')
    axes[0].set_ylabel('θ (rad)')
    axes[0].set_title('Solución Analítica del Péndulo Simple')
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    
    axes[1].plot(t, theta_dot, 'r-', linewidth=2, label='dθ/dt')
    axes[1].set_ylabel('dθ/dt (rad/s)')
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    
    axes[2].plot(t, theta_ddot, 'g-', linewidth=2, label='d²θ/dt²')
    axes[2].set_ylabel('d²θ/dt² (rad/s²)')
    axes[2].set_xlabel('Tiempo (s)')
    axes[2].grid(True, alpha=0.3)
    axes[2].legend()
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Ejemplo de uso
    generator = PendulumDataGenerator(g=9.81, L=1.0, theta0=0.2)
    
    # Generar datos de entrenamiento
    t_train, theta_train = generator.generate_training_data(n_points=50, t_max=2.0)
    
    # Generar datos de test
    t_test, theta_test = generator.generate_test_data(n_points=200, t_max=3.0)
    
    print(f"Datos de entrenamiento: {len(t_train)} puntos")
    print(f"Datos de test: {len(t_test)} puntos")
    print(f"Frecuencia angular: {generator.omega:.4f} rad/s")
    print(f"Período: {2*np.pi/generator.omega:.4f} s")
    
    # Visualizar la solución analítica
    plot_analytical_solution(generator)