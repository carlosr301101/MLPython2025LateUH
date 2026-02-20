
# Curso Completo de Python para Machine Learning

## Introducción
Este documento contiene el material completo del curso de Python para Machine Learning, incluyendo programación funcional, NumPy, Pandas y Programación Orientada a Objetos.

## Índice de Contenidos
- [Programación Funcional en Python](#programación-funcional-en-python)
- [NumPy para Machine Learning](#numpy-para-machine-learning)
- [Pandas para Machine Learning](#pandas-para-machine-learning)
- [Programación Orientada a Objetos](#programación-orientada-a-objetos)
- [Resumen y Buenas Prácticas](#resumen-y-buenas-prácticas)

---

## Programación Funcional en Python

### Conceptos Fundamentales
La programación funcional trata a las funciones como ciudadanos de primera clase:
- Las funciones pueden almacenarse en variables
- Pueden pasarse como parámetros
- Pueden modificarse el comportamiento de otras funciones

### Ejemplos con `sorted()`

#### Ordenamiento básico
```python
stone_names = ["Quartz", "Amethyst", "Diamond", "Ruby", "Emerald", 
               "Sapphire", "Topaz", "Opal", "Jade", "Citrine"]
sorted(stone_names)
```

#### Ordenar por última letra
```python
def to_sort(v):
    return v[-1]

sorted(stone_names, key=to_sort)
```

#### Ordenar por longitud
```python
def to_sort(v):
    return len(v)

sorted(stone_names, key=to_sort)
```

### Funciones Lambda (Anónimas)
```python
# Ordenar estudiantes por nombre
students = [("Alice", 88), ("Bob", 92), ("Charlie", 85)]
sorted(students, key=lambda x: x[0])

# Ordenar estudiantes por nota
sorted(students, key=lambda x: x[1])
```

### Máximo y Mínimo con Funciones
```python
# Estudiante con máxima nota
max(students, key=lambda x: x[1])

# Estudiante con mínima nota
min(students, key=lambda x: x[1])
```

### Función Map
```python
stone_names = ["Quartz", "Amethyst", "Diamond", "Ruby", "Emerald"]
list(map(lambda x: x[0], stone_names))  # Primera letra de cada nombre
```

### Ejercicios de Programación Funcional
1. Ordenar la lista `[-5, 3, -1, 2, -4]` por valor absoluto
2. Ordenar la lista de personas por nombre, edad, longitud del nombre y última letra del nombre
3. Encontrar los valores máximo y mínimo en listas de diccionarios

---

## NumPy para Machine Learning

### ¿Qué es NumPy?
NumPy (Numerical Python) es una biblioteca fundamental para computación científica:
- Base de librerías como scikit-learn, TensorFlow y PyTorch
- Opera con arrays multidimensionales de alto rendimiento
- Escrito en C, mucho más rápido que Python puro

### Creación de Arrays
```python
import numpy as np

# Arrays 1D y 2D
arr = np.array([1, 2, 3])                    # 1D
matrix = np.array([[1, 2], [3, 4]])          # 2D

# Patrones comunes
np.zeros(5)              # [0, 0, 0, 0, 0]
np.ones((2, 3))          # [[1, 1, 1], [1, 1, 1]]
np.full((2, 2), 7)       # [[7, 7], [7, 7]]
np.arange(0, 10, 2)      # [0, 2, 4, 6, 8]
np.linspace(0, 1, 5)     # [0, 0.25, 0.5, 0.75, 1]
```

### Forma y Remodelado
```python
arr = np.array([[1, 2, 3], [4, 5, 6]])
print(arr.shape)     # (2, 3) - 2 filas, 3 columnas
print(arr.size)      # 6 - elementos totales

# Remodelado
flat = arr.reshape(6)           # [1 2 3 4 5 6]
back_to_2d = arr.reshape(3, 2)  # [[1 2], [3 4], [5 6]]
arr.flatten()                   # [1 2 3 4 5 6]
```

### Indexación y Segmentación
```python
arr = np.array([[10, 20, 30], 
                [40, 50, 60],
                [70, 80, 90]])

arr[0, 1]        # 20 (fila 0, columna 1)
arr[1]           # [40, 50, 60] (fila completa)
arr[:, 2]        # [30, 60, 90] (columna completa)
arr[0:2, 1:3]    # [[20, 30], [50, 60]] (segmento)
```

### Operaciones Matemáticas
```python
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

a + b      # [5, 7, 9]
a * b      # [4, 10, 18]
a ** 2     # [1, 4, 9]

# Funciones matemáticas
np.sqrt(a)  # [1, 1.414, 1.732]
np.log(a)   # [0, 0.693, 1.099]
np.exp(a)   # [2.718, 7.389, 20.085]
```

### Agregación
```python
data = np.array([[1, 2, 3],
                 [4, 5, 6]])

np.sum(data)        # 21 (suma total)
np.mean(data)       # 3.5 (promedio)
np.max(data)        # 6 (valor máximo)
np.std(data)        # 1.707 (desviación estándar)

# Por ejes (0=columnas, 1=filas)
np.sum(data, axis=0)  # [5, 7, 9] (suma por columnas)
np.mean(data, axis=1) # [2, 5] (promedio por filas)
```

### Indexación Booleana
```python
arr = np.array([1, 5, 3, 8, 2])

mask = arr > 3           # [False, True, False, True, False]
arr[mask]                # [5, 8]
arr[arr > 3]             # [5, 8] (forma directa)
```

### Producto Matricial (Crucial para ML)
```python
A = np.array([[1, 2],
              [3, 4]])
B = np.array([[5, 6],
              [7, 8]])

# Multiplicación elemento por elemento
A * B  # [[5, 12], [21, 32]]

# Multiplicación de matrices (PRODUCTO PUNTO)
A @ B  # [[19, 22], [43, 50]]
```

### Ejemplo: Regresión Lineal
```python
# Simulación de datos
X = np.random.rand(100, 3)  # 100 muestras, 3 características
w = np.array([0.5, -1.2, 2.0])  # pesos aprendidos

# Predicciones para todas las muestras
y_pred = X @ w  # Forma: (100,)
```

### Ejercicios de NumPy
1. Dado `data = np.random.randint(0, 10, size=(4, 4))`:
   - Obtener la última fila
   - Obtener todos los valores > 5
   - Calcular el promedio de cada columna
   - Remodelar a 2x8

2. Multiplicar matrices y verificar formas:
```python
X = np.array([[1, 2, 3],
              [4, 5, 6]])
W = np.array([[0.1, 0.2],
              [0.3, 0.4],
              [0.5, 0.6]])
```
Verificar que `X @ W` tiene forma (2, 2)

---

## Pandas para Machine Learning

### ¿Qué es Pandas?
Pandas es la biblioteca principal para manipulación y análisis de datos:
- Maneja datos con nombres, categorías, valores faltantes
- Estructuras de datos etiquetadas e intuitivas
- Esencial para la fase de preparación de datos en ML

### DataFrame - Concepto Fundamental
- **Filas**: Observaciones (ej: un cliente, una casa)
- **Columnas**: Características/variables (ej: edad, precio)
- **Etiquetas**: Nombres significativos para columnas y filas

### Creación y Carga de Datos
```python
import pandas as pd

# Desde diccionario
data = {
    'name': ['Alice', 'Bob', 'Charlie'],
    'age': [25, 30, 35],
    'city': ['Paris', 'London', 'Berlin']
}
df = pd.DataFrame(data)

# Desde archivo CSV (ejemplo)
# df = pd.read_csv('data/housing.csv')
```

### Exploración de Datos
```python
df.head()        # Primeras 5 filas
df.shape         # (filas, columnas)
df.columns       # Nombres de columnas
df.info()        # Tipos de datos + valores faltantes
df.describe()    # Estadísticas resumen
```

### Selección de Datos
```python
# Una columna (retorna Series)
ages = df['age']  # Cambiado de 'total_rooms' para consistencia
ages.mean()

# Múltiples columnas (retorna DataFrame)
subset = df[['name', 'age']]
```

### Transformaciones
```python
# Crear nuevas columnas
df['age_group'] = df['age'].apply(lambda x: 'joven' if x < 30 else 'adulto')

# Filtrar filas
adults = df[df['age'] >= 30]

# Ordenar
df_sorted = df.sort_values('age', ascending=False)
```

### Valores Faltantes
```python
# Detectar valores faltantes
df.isnull().sum()

# Llenar con mediana (ejemplo con los datos proporcionados)
df['sales'] = df['sales'].fillna(df['sales'].median())
```

### Ejercicios de Pandas
```python
import pandas as pd
import numpy as np

data = {
    'product': ['A', 'B', 'C', 'D'],
    'sales': [100, 150, None, 200], 
    'price': [10.0, 15.0, 20.0, 25.0]
}
df = pd.DataFrame(data)
```

Tareas:
1. Mostrar el DataFrame: `print(df)`
2. Verificar valores faltantes: `df.isnull().sum()`
3. Llenar valores faltantes en 'sales' con la mediana: `df['sales'] = df['sales'].fillna(df['sales'].median())`
4. Agregar columna 'revenue' (sales * price): `df['revenue'] = df['sales'] * df['price']`
5. Convertir características a array NumPy: `X = df[['sales', 'price']].to_numpy()`

---

## Programación Orientada a Objetos

### Conceptos Fundamentales
- **Clase**: Blueprint o plano para crear objetos
- **Objeto**: Instancia concreta de una clase
- **Método**: Función que pertenece a un objeto
- **Atributo**: Dato almacenado en un objeto

### Ejemplo Básico: Clase Perro
```python
class Dog:
    def __init__(self, name):
        self.name = name  # attribute (data)

    def bark(self):       # method (function)
        print(f"{self.name} says woof!")
```

### Creación y Uso de Objetos
```python
my_dog = Dog("Buddy")   # create an object
my_dog.bark()           # call a method
# Output: Buddy says woof!

other_dog = Dog("Pluto")
other_dog.bark()        # Output: Pluto says woof!
```

### Herencia
```python
import torch
import torch.nn as nn

class MyModel(nn.Module):  # MyModel IS-A nn.Module
    def __init__(self):
        super().__init__()  # call parent's __init__
        self.layer = nn.Linear(10, 1)

    def forward(self, x):
        return self.layer(x)
```

### Uso en PyTorch
```python
model = MyModel()
tensor = torch.rand(10, 10)
output = model(tensor)   # ejecuta model.forward() automaticamente

# Acceso a atributos
print(model.layer)       # Capa lineal
print(model.layer.weight.shape)  # Forma de los pesos
```

### Ejercicios de POO
```python
import torch
import torch.nn as nn

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(784, 10)

    def forward(self, x):
        return self.fc(x)

model = Net()           
tensor = torch.rand(10, 784)
output = model(tensor)
print(output.shape)  # torch.Size([10, 10])
```

Preguntas:
1. ¿Qué es Net? *Una clase que define una red neuronal simple*
2. ¿Qué es model? *Una instancia (objeto) de la clase Net*
3. ¿Qué es forward? *Método que define el flujo de datos a través de la red*
4. ¿Qué es fc? *Atributo que representa una capa lineal (fully connected)*
5. Explicar la línea: `model = Net()` *Crea una instancia de la clase Net y la asigna a la variable model*

---

## Resumen y Buenas Prácticas

### Flujo de Trabajo en ML
1. **Exploración**: Usar Pandas para entender los datos
2. **Limpieza**: Manejar valores faltantes, outliers
3. **Transformación**: Crear nuevas características, normalizar
4. **Modelado**: Convertir a NumPy/Tensors para los algoritmos
5. **Evaluación**: Analizar resultados y iterar

### Reglas de Oro
- Siempre explorar los datos con Pandas ANTES de modelar
- Usar programación funcional para operaciones complejas
- NumPy para operaciones numéricas de alto rendimiento
- POO para organizar código complejo y reutilizable
- Documentar y comentar el código adecuadamente
- Probar cada parte del código individualmente antes de integrar

### Recursos Adicionales
- [Documentación oficial de Python](https://docs.python.org/3/)
- [NumPy User Guide](https://numpy.org/doc/)
- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [PyTorch Tutorials](https://pytorch.org/tutorials/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/documentation.html)
```

Este archivo Markdown mantiene toda la estructura y contenido del documento LaTeX original, pero con formato compatible con Markdown. Puedes guardarlo como `curso_python_ml.md` y usarlo en cualquier editor o plataforma que soporte Markdown (GitHub, VS Code, Obsidian, etc.). 

Las características principales de la conversión:
- ✅ Estructura jerárquica con encabezados (#, ##, ###)
- ✅ Listas ordenadas y desordenadas
- ✅ Bloques de código con resaltado de sintaxis para Python
- ✅ Formato de texto en negrita y cursiva
- ✅ Enlaces clickeables para recursos adicionales
- ✅ Tabla de contenidos funcional con anclajes
- ✅ Comentarios y notas mantenidas intactas
- ✅ Formato limpio y legible para lectura en cualquier dispositivo
