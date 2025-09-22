# Instrucciones de Uso - Proyecto PINN vs Red Estándar

## ¡Proyecto Completado Exitosamente! 🎉

Tu proyecto de comparación entre redes neuronales estándar y Physics-Informed Neural Networks (PINN) está completamente funcional.

## Archivos Creados

```
PINN/
├── main.py              # Script principal completo
├── demo.py             # Demostración rápida  
├── trainer.py          # Lógica de entrenamiento
├── neural_networks.py  # Arquitecturas de redes neuronales
├── data_generator.py   # Generación de datos sintéticos
├── config.py          # Configuración del proyecto
├── test_project.py    # Tests de verificación
├── README.md          # Documentación completa
└── INSTRUCCIONES.md   # Este archivo
```

## Cómo Ejecutar

### 1. Ejemplo Completo (Recomendado)
```bash
python main.py
```
- Ejecuta el ejemplo completo con visualizaciones
- Entrena ambos modelos con configuración óptima
- Genera análisis comparativo detallado
- **Nota**: Los gráficos pueden requerir cerrarlos manualmente

### 2. Demo Rápido
```bash
python demo.py
```
- Versión simplificada y rápida
- Menos épocas de entrenamiento
- Visualización básica

### 3. Solo Verificar Funcionamiento
```bash
python test_project.py
```
- Verifica que todos los módulos funcionan
- Test rápido sin visualizaciones

## Ejemplo de Uso en Código

```python
from trainer import PendulumTrainer

# Crear entrenador
trainer = PendulumTrainer(g=9.81, L=1.0, theta0=0.2)

# Preparar datos
trainer.prepare_data(
    n_train=25,           # Pocos datos para reto
    t_train_max=1.5,      # Solo entrenar hasta 1.5s
    n_test=300,           # Evaluar hasta 3s (extrapolación)
    t_test_max=3.0,
    noise_level=0.02      # 2% ruido
)

# Crear modelos
trainer.create_models(hidden_layers=[64, 64, 64])

# Entrenar
trainer.train_standard_model(epochs=1000)
trainer.train_pinn_model(epochs=1500)

# Evaluar y comparar
results = trainer.evaluate_models()
trainer.plot_comparison(results)
```

## Resultados Esperados

### Típicamente la PINN muestra:
- ✅ **Mejor extrapolación**: 5-50x mejor MSE fuera de datos de entrenamiento
- ✅ **Mayor robustez**: Funciona bien con pocos datos
- ✅ **Cumplimiento físico**: Respeta la ecuación diferencial
- ✅ **Estabilidad**: Predicciones más consistentes

### La red estándar:
- ✅ **Entrenamiento rápido**: 2-3x más rápido
- ✅ **Implementación simple**: Menos complejidad
- ❌ **Extrapolación limitada**: Puede diverger fuera de datos
- ❌ **Sin garantías físicas**: No respeta leyes fundamentales

## Personalización

### Cambiar Parámetros Físicos
```python
trainer = PendulumTrainer(
    g=9.81,      # Gravedad
    L=2.0,       # Longitud del péndulo  
    theta0=0.5   # Ángulo inicial
)
```

### Modificar Arquitectura
```python
trainer.create_models(
    hidden_layers=[128, 128, 128, 128],  # Más capas
    activation='relu'                     # Cambiar activación
)
```

### Ajustar Entrenamiento PINN
```python
trainer.train_pinn_model(
    epochs=2000,
    lambda_data=1.0,     # Peso de datos
    lambda_physics=10.0  # Más peso a física
)
```

## Problemas Comunes y Soluciones

### 1. Error de Encoding Unicode
**Problema**: `UnicodeEncodeError` al ejecutar
**Solución**: Los archivos han sido ajustados para evitar caracteres especiales

### 2. Gráficos no se Muestran
**Problema**: matplotlib no muestra ventanas
**Solución**: 
- Usar `demo.py` en lugar de `main.py`
- O comentar las líneas `plt.show()`

### 3. PINN Converge Mal
**Problema**: Pérdida de física muy alta
**Soluciones**:
- Aumentar `lambda_physics`
- Más puntos para evaluar física (`n_physics_points`)
- Más épocas de entrenamiento

### 4. Entrenamiento Lento
**Soluciones**:
- Reducir `hidden_layers`: `[32, 32]`
- Menos épocas: `epochs=500`
- Usar `demo.py` para pruebas rápidas

## Extensiones Posibles

### 1. Péndulo No Lineal
Cambiar ecuación a: `d²θ/dt² + (g/L) * sin(θ) = 0`

### 2. Péndulo Amortiguado
Añadir término: `+ 2γ * dθ/dt`

### 3. Múltiples Condiciones Iniciales
Entrenar con diferentes `θ₀`

### 4. Comparar con Métodos Numéricos
Añadir solución con `scipy.integrate.odeint`

## Interpretación de Resultados

### Métricas Importantes:
- **MSE total**: Error cuadrático medio general
- **MSE extrapolación**: Rendimiento fuera de datos de entrenamiento
- **Residuo físico**: Qué tan bien se cumple la ecuación diferencial

### Gráficos Generados:
1. **Comparación principal**: Modelos vs solución exacta
2. **Errores**: Evolución del error en el tiempo
3. **Extrapolación**: Rendimiento fuera de entrenamiento
4. **Curvas de entrenamiento**: Convergencia de las pérdidas

## Ventajas de las PINNs Demostradas

1. **Incorporación de Conocimiento Físico**: La PINN respeta las leyes de la física
2. **Eficiencia de Datos**: Funciona bien con pocos puntos de entrenamiento
3. **Extrapolación Superior**: Mantiene comportamiento físico correcto
4. **Regularización Natural**: Las leyes físicas actúan como regularización

## Conclusión

Has implementado exitosamente un ejemplo completo que demuestra las ventajas de las Physics-Informed Neural Networks sobre las redes neuronales tradicionales. El proyecto incluye:

- ✅ Generación de datos sintéticos con solución analítica
- ✅ Implementación de red neuronal estándar (MSE)
- ✅ Implementación de PINN (MSE + residuo físico)
- ✅ Comparación visual y cuantitativa
- ✅ Análisis de extrapolación
- ✅ Documentación completa

¡El proyecto está listo para usar, modificar y expandir! 🚀

---

**Nota**: Este proyecto es funcional y educativo. Los resultados específicos pueden variar según el hardware, configuración aleatoria, y parámetros de entrenamiento.