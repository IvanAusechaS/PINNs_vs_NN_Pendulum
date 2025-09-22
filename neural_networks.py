"""
Definición de arquitecturas de redes neuronales para el problema del péndulo.
Incluye tanto la red estándar como la PINN.
"""

import torch
import torch.nn as nn
import numpy as np

class PendulumMLP(nn.Module):
    """
    Red neuronal multicapa (MLP) para aproximar la solución del péndulo.
    """
    
    def __init__(self, hidden_layers=[50, 50, 50], activation='tanh'):
        """
        Inicializar la red neuronal.
        
        Args:
            hidden_layers (list): Lista con el número de neuronas en cada capa oculta
            activation (str): Función de activación ('tanh', 'relu', 'sigmoid')
        """
        super(PendulumMLP, self).__init__()
        
        # Configurar función de activación
        if activation == 'tanh':
            self.activation = nn.Tanh()
        elif activation == 'relu':
            self.activation = nn.ReLU()
        elif activation == 'sigmoid':
            self.activation = nn.Sigmoid()
        else:
            raise ValueError(f"Activación no soportada: {activation}")
        
        # Construir capas de la red
        layers = []
        input_size = 1  # Solo tiempo como entrada
        
        # Capas ocultas
        for hidden_size in hidden_layers:
            layers.append(nn.Linear(input_size, hidden_size))
            layers.append(self.activation)
            input_size = hidden_size
        
        # Capa de salida (θ)
        layers.append(nn.Linear(input_size, 1))
        
        self.network = nn.Sequential(*layers)
        
        # Inicialización Xavier/Glorot
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Inicializar pesos usando Xavier/Glorot con ajuste para el problema."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        
        # Ajustar la última capa para que produzca valores en el rango correcto
        # El péndulo oscila entre -theta0 y +theta0, así que ajustamos la escala
        with torch.no_grad():
            if hasattr(self.network[-1], 'weight'):
                self.network[-1].weight.data *= 0.1  # Reducir la escala inicial
                self.network[-1].bias.data.fill_(0.1)  # Bias pequeño positivo
    
    def forward(self, t):
        """
        Forward pass de la red.
        
        Args:
            t (tensor): Tensor de tiempo de forma [batch_size, 1]
            
        Returns:
            tensor: Predicción de θ(t)
        """
        return self.network(t)
    
    def compute_derivatives(self, t):
        """
        Calcular las derivadas de la salida respecto al tiempo usando autograd.
        
        Args:
            t (tensor): Tensor de tiempo con requires_grad=True
            
        Returns:
            tuple: (theta, theta_t, theta_tt) - función y sus derivadas
        """
        # Asegurar que t requiere gradientes
        t.requires_grad_(True)
        
        # Forward pass
        theta = self.forward(t)
        
        # Primera derivada: dθ/dt
        theta_t = torch.autograd.grad(
            outputs=theta,
            inputs=t,
            grad_outputs=torch.ones_like(theta),
            create_graph=True,
            retain_graph=True
        )[0]
        
        # Segunda derivada: d²θ/dt²
        theta_tt = torch.autograd.grad(
            outputs=theta_t,
            inputs=t,
            grad_outputs=torch.ones_like(theta_t),
            create_graph=True,
            retain_graph=True
        )[0]
        
        return theta, theta_t, theta_tt

class StandardNN:
    """
    Entrenador para red neuronal estándar (solo ajuste de datos).
    """
    
    def __init__(self, model, learning_rate=0.001, device='cpu'):
        """
        Inicializar el entrenador estándar.
        
        Args:
            model: Modelo de red neuronal
            learning_rate (float): Tasa de aprendizaje
            device (str): Dispositivo de cómputo
        """
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()
        self.losses = []
    
    def train_step(self, t_batch, theta_batch):
        """
        Realizar un paso de entrenamiento.
        
        Args:
            t_batch (tensor): Batch de tiempo
            theta_batch (tensor): Batch de ángulos verdaderos
            
        Returns:
            float: Pérdida del paso actual
        """
        self.optimizer.zero_grad()
        
        # Forward pass
        theta_pred = self.model(t_batch)
        
        # Calcular pérdida (solo MSE de datos)
        data_loss = self.criterion(theta_pred, theta_batch)
        
        # Backward pass
        data_loss.backward()
        self.optimizer.step()
        
        return data_loss.item()
    
    def train(self, t_train, theta_train, epochs=1000, batch_size=None, verbose=True):
        """
        Entrenar el modelo.
        
        Args:
            t_train (tensor): Datos de tiempo de entrenamiento
            theta_train (tensor): Datos de ángulo de entrenamiento
            epochs (int): Número de épocas
            batch_size (int): Tamaño del batch (None = batch completo)
            verbose (bool): Mostrar progreso
        """
        self.model.train()
        
        # Mover datos al dispositivo
        t_train = t_train.to(self.device)
        theta_train = theta_train.to(self.device)
        
        # Si no se especifica batch_size, usar todos los datos
        if batch_size is None:
            batch_size = len(t_train)
        
        for epoch in range(epochs):
            epoch_loss = 0.0
            n_batches = 0
            
            # Mezclar datos
            indices = torch.randperm(len(t_train))
            
            for i in range(0, len(t_train), batch_size):
                batch_indices = indices[i:i+batch_size]
                t_batch = t_train[batch_indices]
                theta_batch = theta_train[batch_indices]
                
                loss = self.train_step(t_batch, theta_batch)
                epoch_loss += loss
                n_batches += 1
            
            avg_loss = epoch_loss / n_batches
            self.losses.append(avg_loss)
            
            if verbose and (epoch + 1) % 100 == 0:
                print(f"Época {epoch+1}/{epochs}, Pérdida: {avg_loss:.6f}")
    
    def predict(self, t):
        """
        Realizar predicciones.
        
        Args:
            t (tensor): Puntos de tiempo para predicción
            
        Returns:
            tensor: Predicciones de θ(t)
        """
        self.model.eval()
        with torch.no_grad():
            t = t.to(self.device)
            return self.model(t)

class PINN:
    """
    Physics-Informed Neural Network para el péndulo simple.
    """
    
    def __init__(self, model, g=9.81, L=1.0, learning_rate=0.001, 
                 lambda_data=1.0, lambda_physics=1.0, device='cpu'):
        """
        Inicializar la PINN.
        
        Args:
            model: Modelo de red neuronal
            g (float): Aceleración gravitacional
            L (float): Longitud del péndulo
            learning_rate (float): Tasa de aprendizaje
            lambda_data (float): Peso para la pérdida de datos
            lambda_physics (float): Peso para la pérdida de física
            device (str): Dispositivo de cómputo
        """
        self.model = model.to(device)
        self.device = device
        self.g = g
        self.L = L
        self.omega_squared = g / L  # (g/L)
        
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()
        
        # Pesos para las diferentes componentes de la pérdida
        self.lambda_data = lambda_data
        self.lambda_physics = lambda_physics
        
        # Historial de pérdidas
        self.losses = []
        self.data_losses = []
        self.physics_losses = []
        self.ic_losses = []
    
    def physics_loss(self, t_physics):
        """
        Calcular la pérdida de física (residuo de la ecuación diferencial).
        
        Args:
            t_physics (tensor): Puntos de tiempo para evaluar la física
            
        Returns:
            tensor: Pérdida de física
        """
        # Calcular derivadas
        theta, theta_t, theta_tt = self.model.compute_derivatives(t_physics)
        
        # Residuo de la ecuación: d²θ/dt² + (g/L) * θ = 0
        residual = theta_tt + self.omega_squared * theta
        
        # Pérdida como MSE del residual (debería ser 0)
        physics_loss = torch.mean(residual**2)
        
        return physics_loss
    
    def initial_conditions_loss(self, theta0=0.2):
        """
        Calcular la pérdida de condiciones iniciales.
        
        Args:
            theta0 (float): Ángulo inicial
            
        Returns:
            tensor: Pérdida de condiciones iniciales
        """
        t_zero = torch.zeros(1, 1, device=self.device, requires_grad=True)
        
        # θ(0) = θ0
        theta_0 = self.model(t_zero)
        ic_loss_position = (theta_0 - theta0)**2
        
        # dθ/dt(0) = 0
        theta, theta_t, _ = self.model.compute_derivatives(t_zero)
        ic_loss_velocity = theta_t**2
        
        return ic_loss_position + ic_loss_velocity
    
    def train_step(self, t_data, theta_data, t_physics, theta0=0.2):
        """
        Realizar un paso de entrenamiento de la PINN.
        
        Args:
            t_data (tensor): Puntos de tiempo con datos conocidos
            theta_data (tensor): Valores conocidos de θ
            t_physics (tensor): Puntos de tiempo para evaluar física
            theta0 (float): Ángulo inicial para condiciones iniciales
            
        Returns:
            tuple: (pérdida_total, pérdida_datos, pérdida_física, pérdida_ic)
        """
        self.optimizer.zero_grad()
        
        # Pérdida de datos
        theta_pred = self.model(t_data)
        data_loss = self.criterion(theta_pred, theta_data)
        
        # Pérdida de física
        phys_loss = self.physics_loss(t_physics)
        
        # Pérdida de condiciones iniciales
        ic_loss = self.initial_conditions_loss(theta0)
        
        # Balance adaptativo de pérdidas mejorado
        # Objetivo: mantener pérdidas en el mismo orden de magnitud
        with torch.no_grad():
            data_scale = data_loss.item()
            phys_scale = phys_loss.item()
            ic_scale = ic_loss.item()
            
            # Balance más agresivo para pérdidas muy dispares
            if phys_scale > 100 * data_scale:
                # Física muy dominante - reducir drásticamente
                physics_weight = self.lambda_physics * 0.01
            elif phys_scale > 50 * data_scale:
                physics_weight = self.lambda_physics * 0.02
            elif phys_scale > 20 * data_scale:
                physics_weight = self.lambda_physics * 0.05
            elif phys_scale > 10 * data_scale:
                physics_weight = self.lambda_physics * 0.1
            elif phys_scale > 5 * data_scale:
                physics_weight = self.lambda_physics * 0.2
            elif phys_scale < 0.1 * data_scale:
                # Si física es muy pequeña, aumentar moderadamente
                physics_weight = self.lambda_physics * 1.5
            else:
                physics_weight = self.lambda_physics
                
            # Peso fijo pequeño para condiciones iniciales
            ic_weight = 0.05  # Reducido de 0.1
        
        # Pérdida total
        total_loss = (self.lambda_data * data_loss + 
                     physics_weight * phys_loss +
                     ic_weight * ic_loss)
        
        # Backward pass
        total_loss.backward()
        self.optimizer.step()
        
        return total_loss.item(), data_loss.item(), phys_loss.item(), ic_loss.item()
    
    def train(self, t_train, theta_train, t_physics, epochs=1000, 
              batch_size=None, verbose=True, theta0=0.2, warmup_epochs=200):
        """
        Entrenar la PINN con warmup gradual.
        
        Args:
            t_train (tensor): Datos de tiempo de entrenamiento
            theta_train (tensor): Datos de ángulo de entrenamiento
            t_physics (tensor): Puntos para evaluar física
            epochs (int): Número de épocas
            batch_size (int): Tamaño del batch
            verbose (bool): Mostrar progreso
            theta0 (float): Ángulo inicial
            warmup_epochs (int): Épocas de warmup para pérdida de física
        """
        self.model.train()
        
        # Mover datos al dispositivo
        t_train = t_train.to(self.device)
        theta_train = theta_train.to(self.device)
        t_physics = t_physics.to(self.device)
        
        if batch_size is None:
            batch_size = len(t_train)
        
        # Guardar lambda_physics original
        original_lambda_physics = self.lambda_physics
        
        for epoch in range(epochs):
            # Warmup gradual de la pérdida de física
            if epoch < warmup_epochs:
                # Empezar con peso muy bajo y aumentar gradualmente
                warmup_factor = epoch / warmup_epochs
                self.lambda_physics = original_lambda_physics * (0.01 + 0.99 * warmup_factor)
            else:
                self.lambda_physics = original_lambda_physics
            
            epoch_total_loss = 0.0
            epoch_data_loss = 0.0
            epoch_physics_loss = 0.0
            epoch_ic_loss = 0.0
            n_batches = 0
            
            # Mezclar datos
            indices = torch.randperm(len(t_train))
            
            for i in range(0, len(t_train), batch_size):
                batch_indices = indices[i:i+batch_size]
                t_batch = t_train[batch_indices]
                theta_batch = theta_train[batch_indices]
                
                total_loss, data_loss, phys_loss, ic_loss = self.train_step(
                    t_batch, theta_batch, t_physics, theta0)
                
                epoch_total_loss += total_loss
                epoch_data_loss += data_loss
                epoch_physics_loss += phys_loss
                epoch_ic_loss += ic_loss
                n_batches += 1
            
            # Promediar pérdidas
            avg_total_loss = epoch_total_loss / n_batches
            avg_data_loss = epoch_data_loss / n_batches
            avg_physics_loss = epoch_physics_loss / n_batches
            avg_ic_loss = epoch_ic_loss / n_batches
            
            self.losses.append(avg_total_loss)
            self.data_losses.append(avg_data_loss)
            self.physics_losses.append(avg_physics_loss)
            self.ic_losses.append(avg_ic_loss)
            
            if verbose and (epoch + 1) % 200 == 0:
                print(f"Época {epoch+1}/{epochs}")
                print(f"  Pérdida total: {avg_total_loss:.6f}")
                print(f"  Pérdida datos: {avg_data_loss:.6f}")
                print(f"  Pérdida física: {avg_physics_loss:.6f}")
                print(f"  Pérdida IC: {avg_ic_loss:.6f}")
                if epoch < warmup_epochs:
                    print(f"  Lambda physics (warmup): {self.lambda_physics:.4f}")
        
        # Restaurar lambda_physics original
        self.lambda_physics = original_lambda_physics
    
    def predict(self, t):
        """
        Realizar predicciones.
        
        Args:
            t (tensor): Puntos de tiempo para predicción
            
        Returns:
            tensor: Predicciones de θ(t)
        """
        self.model.eval()
        with torch.no_grad():
            t = t.to(self.device)
            return self.model(t)

if __name__ == "__main__":
    # Ejemplo de uso básico
    print("Creando modelo MLP...")
    model = PendulumMLP(hidden_layers=[50, 50, 50], activation='tanh')
    print(f"Modelo creado con {sum(p.numel() for p in model.parameters())} parámetros")
    
    # Test forward pass
    t_test = torch.randn(10, 1)
    output = model(t_test)
    print(f"Forma de salida: {output.shape}")
    
    # Test derivatives
    t_test.requires_grad_(True)
    theta, theta_t, theta_tt = model.compute_derivatives(t_test)
    print(f"Derivadas calculadas correctamente: {theta.shape}, {theta_t.shape}, {theta_tt.shape}")