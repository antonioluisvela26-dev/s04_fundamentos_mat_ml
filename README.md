Actividad individual: auditoría y calibración del

consumo de un dron de reparto

1. Contexto
Un equipo técnico está revisando la telemetría de un dron utilizado en tareas de reparto. Para cada
tarea se han registrado la distancia recorrida, la carga transportada, la velocidad media del viento y
el consumo energético. El equipo necesita comprobar que los datos están bien representados, estudiar
qué cambia al seleccionar determinadas condiciones operativas y establecer referencias de consumo
para dos propósitos distintos.
Durante DR-12 se activó la geocerca de seguridad y el dron tuvo que mantenerse en vuelo antes de
completar un desvío. El consumo registrado es válido: no se trata de una errata ni de un valor perdido.
La incidencia debe conservarse en el registro original, aunque puede justificarse una selección separada
cuando la pregunta se refiera al funcionamiento ordinario.
El trabajo integra dos problemas inseparables. Primero tendrás que demostrar que comprendes cómo
se organizan y seleccionan las observaciones mediante X, y, los identificadores y las máscaras. Después
utilizarás el consumo para construir un predictor constante, medir sus errores y ajustar una referencia
mediante una rejilla y descenso del gradiente.
2. Producto que debes entregar
Entrega un único archivo:
s04_fundamentos_mat_ml.py
El script deberá ejecutarse de principio a fin sin modificar los datos, solicitar entradas manuales ni
utilizar rutas absolutas. Organízalo mediante títulos de sección, funciones y nombres descriptivos. Los

resultados deberán aparecer identificados y acompañados por las interpretaciones solicitadas, incor-
poradas como comentarios próximos al cálculo o como textos impresos por el propio programa.

Las gráficas podrán guardarse automáticamente en la misma carpeta para comprobar la ejecución, pero
no forman parte de la entrega. No debes preparar un informe separado ni entregar un notebook.
3. Datos de partida
El conjunto contiene doce tareas realizadas con el mismo modelo de dron. Es suficientemente amplio
para practicar selecciones y comprobar la correspondencia entre estructuras, pero sigue siendo un
conjunto pequeño, sintético y didáctico. No permite estimar con fiabilidad el funcionamiento futuro,
demostrar que una característica causa un consumo determinado ni entrenar y evaluar un modelo
predictivo completo.

1 / 9

Tarea Distancia Carga Viento Consumo Estado registrado
DR-01 2,4 km 1,0 kg 2,0 m/s 58,6 Wh Ordinaria
DR-02 3,1 km 1,8 kg 3,5 m/s 64,2 Wh Ordinaria
DR-03 4,8 km 2,4 kg 2,5 m/s 72,9 Wh Ordinaria
DR-04 5,5 km 1,2 kg 5,8 m/s 78,4 Wh Ordinaria
DR-05 2,9 km 3,0 kg 1,8 m/s 64,8 Wh Ordinaria
DR-06 4,2 km 0,8 kg 4,2 m/s 69,7 Wh Ordinaria
DR-07 6,1 km 2,8 kg 3,0 m/s 84,3 Wh Ordinaria
DR-08 3,7 km 2,1 kg 6,5 m/s 72,6 Wh Ordinaria
DR-09 5,0 km 3,5 kg 4,8 m/s 82,1 Wh Ordinaria
DR-10 2,6 km 1,5 kg 7,2 m/s 66,5 Wh Ordinaria
DR-11 4,5 km 2,7 kg 2,2 m/s 75,8 Wh Ordinaria
DR-12 5,8 km 2,0 kg 6,0 m/s 101,4 Wh Incidencia de geocerca y desvío
Utiliza exactamente este punto de partida:
import numpy as np
import matplotlib.pyplot as plt
tareas_id = np.array([
"DR-01", "DR-02", "DR-03", "DR-04", "DR-05", "DR-06",
"DR-07", "DR-08", "DR-09", "DR-10", "DR-11", "DR-12",
])
nombres_caracteristicas = np.array([
"distancia_km",
"carga_kg",
"viento_m_s",
])
X = np.array([
[2.4, 1.0, 2.0],
[3.1, 1.8, 3.5],
[4.8, 2.4, 2.5],
[5.5, 1.2, 5.8],
[2.9, 3.0, 1.8],
[4.2, 0.8, 4.2],
[6.1, 2.8, 3.0],
[3.7, 2.1, 6.5],
[5.0, 3.5, 4.8],

2 / 9

[2.6, 1.5, 7.2],
[4.5, 2.7, 2.2],
[5.8, 2.0, 6.0],
])
y = np.array([
58.6, 64.2, 72.9, 78.4, 64.8, 69.7,
84.3, 72.6, 82.1, 66.5, 75.8, 101.4,
])
es_tarea_ordinaria = np.array([
True, True, True, True, True, True,
True, True, True, True, True, False,
])
La posición de cada fila debe mantenerse: X[i], y[i], tareas_id[i] y es_tarea_ordinaria[i]
describen la misma tarea.
4. Convenciones matemáticas
El predictor constante emplea un solo parámetro y devuelve la misma estimación para todas las tareas:

ŷi = θ.

Utiliza durante toda la actividad esta convención para el error firmado:

ei = yi − ŷi
.

Las funciones de coste son:

JMAE(θ) =
1
n ∑
n
i=1
| yi − θ |,

JMSE(θ) =
1
n ∑
n
i=1
(yi − θ)
2
.

Para aplicar descenso del gradiente al MSE utilizarás esta derivada proporcionada:

J
′
MSE(θ) =
2
n ∑
n
i=1
(θ − yi
),

y la regla de actualización:

θt+1 = θt − ηJ
′
MSE(θt
).

No necesitas deducir la derivada. Sí debes interpretar su signo, el desplazamiento producido y la
evolución del coste.

3 / 9

5. Trabajo que debes realizar
Parte A. Auditar la representación
Antes de ejecutar las comprobaciones, escribe como comentarios qué forma esperas encontrar en X, y,
tareas_id y es_tarea_ordinaria. Después:
1. muestra shape, ndim, size y dtype de X e y
2. comprueba que el número de filas de X coincide con las longitudes de y, tareas_id y
es_tarea_ordinaria

3. explica qué representan los dos ejes de X y por qué tareas_id no se ha incorporado como caracte-
rística numérica;

4. muestra la fila correspondiente a DR-04, la columna de viento y la submatriz formada por distancia
y viento;
5. compara X[3] con X[3:4]: anticipa sus formas y explica por qué contienen los mismos tres valores,
pero no tienen la misma forma;

6. indica las unidades y el orden de las tres columnas, de modo que la fila de una tarea pueda inter-
pretarse sin ambigüedad.

No basta con imprimir los arrays: cada selección debe estar rotulada y acompañada por una explicación
breve de la información que conserva.
Parte B. Construir y aplicar selecciones coordinadas
Crea una máscara denominada hay_viento_fuerte que seleccione las tareas cuyo viento sea igual o
superior a 5.0 m/s. Debes construirla a partir de la columna correspondiente de X, no escribiendo
manualmente una lista de valores booleanos.
Antes de efectuar cada selección, anticipa mediante un comentario cuántas filas esperas obtener y
cuál será la forma resultante. Aplica después la misma máscara a tareas_id, X e y, y muestra las
tareas seleccionadas con sus características y consumos. Comprueba que las tres estructuras conservan
longitudes compatibles.
Repite la selección mediante es_tarea_ordinaria, sin alterar ni sobrescribir los arrays originales.
Explica:
• qué criterio construye cada máscara;
• qué información se conserva y cuál queda fuera de la selección;
• por qué seleccionar solamente y y mantener todas las filas de X rompería la correspondencia entre
observaciones;
• por qué la máscara de tareas ordinarias procede del contexto registrado y no puede reconstruirse
con certeza observando únicamente el valor de consumo.
Parte C. Describir el consumo sin exceder los datos
Calcula la media, la mediana y la desviación típica descriptiva del consumo para:
• las doce tareas;

4 / 9

• las once tareas ordinarias;
• las tareas con viento fuerte.
Mantén ddof=0 en la desviación típica. Presenta cada resumen con etiquetas y unidades. Compara los
resultados y explica qué medidas cambian más al incorporar DR-12.
La selección de viento fuerte sirve para conectar una condición almacenada en X con los consumos
asociados de y. No afirmes que el viento causa por sí solo las diferencias observadas: el subconjunto es

pequeño, intervienen otras características y una de sus tareas contiene además una incidencia docu-
mentada. Indica al menos dos razones por las que esta comparación descriptiva no permite establecer

una relación causal ni generalizar a futuras tareas.
Parte D. Construir el predictor y examinar sus errores
Utiliza primero:
theta_prueba = 73.0
Construye un array de predicciones constantes y calcula los errores firmados, absolutos y cuadrados
de las doce tareas. Muestra una tabla legible que reúna, para cada tarea, el identificador, el consumo
observado, la predicción y los tres errores.
Explica qué significa un error positivo y uno negativo según la convención adoptada. Calcula también
la suma y la media de los errores firmados. Repite esta última comprobación utilizando como parámetro
la media de y y explica por qué los errores firmados pueden compensarse aunque las predicciones
individuales no sean exactas.
Parte E. Implementar y comparar MAE y MSE
Define estas funciones sin escribir los resultados esperados dentro del código:
def calcular_mae(valores, theta):
# Devuelve el error absoluto medio.

def calcular_mse(valores, theta):
# Devuelve el error cuadrático medio.
Evalúalas sobre la serie completa para estos candidatos:
candidatos = np.array([68.0, 73.0, 75.0, 80.0])
Presenta una tabla con los costes y sus unidades. Explica por qué MAE y MSE no se comparan entre
sí atendiendo únicamente a cuál devuelve el número menor y analiza qué efecto tiene DR-12 sobre el
criterio cuadrático.

5 / 9

Parte F. Localizar mínimos mediante una rejilla
Construye la siguiente rejilla:
thetas = np.arange(55.0, 105.0 + 0.1, 0.1)
Calcula MAE y MSE para cada candidato sobre las doce tareas. Utiliza np.argmin para localizar los
parámetros con menor coste. En MAE, usa además np.isclose para identificar todos los candidatos
de la rejilla que sean equivalentes al mínimo dentro de la tolerancia numérica.
Compara los resultados con la mediana y la media de y. Explica la diferencia entre el parámetro que
minimiza el coste y el valor mínimo del coste, y señala cómo limita la resolución de 0.1 Wh la precisión
comunicada.
Representa MAE y MSE en dos subgráficos. Incluye títulos, ejes con unidades, rejilla y marcas de los
mínimos o de la zona mínima. Guarda automáticamente la figura como:
s04_curvas_coste.png

El archivo gráfico es una salida del programa para facilitar la comprobación; no es un segundo entre-
gable.

Parte G. Aplicar descenso del gradiente
Implementa la derivada proporcionada y una función de descenso del gradiente que reciba los datos,
el parámetro inicial, la tasa y el número de iteraciones. El historial debe conservar, como mínimo, la
iteración, el valor de θ, la pendiente y el MSE antes de cada actualización.
Realiza el ajuste principal sobre la serie completa con:
theta_inicial = 60.0
eta_estable = 0.2
iteraciones = 10
Muestra el historial y explica las dos primeras actualizaciones: signo de la pendiente, dirección
del movimiento, tamaño del desplazamiento y cambio del coste. Compara el último parámetro con
el mínimo MSE localizado mediante la rejilla y explica cualquier pequeña diferencia atendiendo al
número de iteraciones y a la resolución de la búsqueda.
Como comprobación breve, reutiliza la misma función durante cuatro iteraciones con eta_inadecuada
= 1.1. No se pide buscar una tasa óptima. Describe si la trayectoria cruza el mínimo, si los saltos crecen
o disminuyen y cómo evoluciona el coste. Esta comparación debe mostrar por qué una dirección local
correcta no garantiza un proceso estable cuando el paso es excesivo.
Representa en una figura la trayectoria de θ y la evolución del MSE para ambas tasas. Puedes usar
escala logarítmica en el eje del coste. Guarda la figura como:

6 / 9

s04_descenso_gradiente.png
Estas gráficas tampoco forman parte de la entrega: deben poder regenerarse al ejecutar el script.
Parte H. Emitir un dictamen técnico integrado
Cierra el programa con un texto razonado que utilice los resultados obtenidos y responda a estas
cuestiones.
Referencia del consumo ordinario. Propón una referencia para comparar futuras tareas ordinarias.
Indica qué observaciones utilizarías, qué criterio respalda tu elección y qué tratamiento darías a DR-12
sin borrarla del registro original.
Referencia del consumo total observado. Propón una referencia para repartir entre las doce tareas
todo el consumo realmente registrado. Explica por qué esta pregunta puede conducir a una decisión
distinta de la anterior.
Alcance y límites. Explica qué función han desempeñado X y sus máscaras durante la auditoría, qué
información ignora el predictor constante y por qué el análisis de doce tareas no permite afirmar que se
haya entrenado y evaluado un modelo capaz de generalizar. Incluye también una limitación relacionada
con las variables no registradas o con la incidencia.
Una referencia numérica sin propósito, datos incluidos y limitación explícita no constituye un dictamen
completo.
6. Organización mínima del script
Utiliza esta secuencia para que el producto pueda revisarse y ejecutarse con claridad:
1. importaciones y datos;
2. auditoría de X, y e identificadores;
3. selecciones coordinadas;
4. estadísticos descriptivos;
5. predicciones y errores;
6. funciones MAE y MSE;
7. rejilla y curvas de coste;
8. descenso del gradiente y comparación breve de tasas;
9. dictamen técnico;
10. declaración de uso de asistentes de IA.
Puedes crear funciones auxiliares para evitar repeticiones. No redondees los valores dentro de los
cálculos: limita el formato decimal a las salidas mostradas.

7 / 9

7. Qué se evaluará
Indicador Nivel adecuado
Representación e interpretación Distingues observaciones, características, objetivo e
identificadores; anticipas e interpretas formas, ejes, unidades
y selecciones.

Selección y uso reproducible de
herramientas

Construyes máscaras desde los datos, las aplicas de forma
coordinada y produces un programa ejecutable con
resultados y visualizaciones identificados.

Errores, costes y ajuste elemental Calculas e interpretas estadísticos, errores, MAE y MSE;
localizas mínimos y explicas la trayectoria del descenso del
gradiente.

Decisión y límites Propones referencias coherentes con cada propósito,
justificas el tratamiento de la incidencia y delimitas lo que el
pequeño conjunto y el predictor constante permiten
concluir.

Cada indicador se valorará como no evidenciado, inicial, adecuado o avanzado. Un programa que
se ejecuta no demuestra por sí solo el aprendizaje si las formas, selecciones, resultados y decisiones no
se interpretan.
8. Uso de asistentes de IA
Puedes utilizar asistentes de IA para consultar sintaxis, localizar errores o revisar una explicación.
Debes comprender todas las líneas entregadas, comprobar los cálculos y poder anticipar el efecto de
una modificación en los datos o en una selección.
Incluye al final del script, como comentarios, esta declaración:
Herramientas utilizadas:
Uso realizado:
Partes revisadas o modificadas:
Errores o limitaciones detectados:
Decisiones tomadas por el estudiante:
Si no has utilizado asistentes, indícalo expresamente. No es necesario entregar el historial completo de
la conversación.
9. Comprobación antes de entregar
• El archivo se llama exactamente s04_fundamentos_mat_ml.py.
• El script se ejecuta de principio a fin sin entradas manuales ni rutas absolutas.
• Los arrays originales y el orden de las tareas se conservan.

8 / 9

• Las formas se anticipan y se interpretan, no solo se imprimen.
• Las máscaras se aplican conjuntamente a identificadores, X e y.
• Los estadísticos y costes aparecen con sus unidades.
• Los errores siguen la convención ei = yi − ŷi
.

• Las funciones MAE y MSE calculan los resultados a partir de los datos.
• La rejilla, las curvas y los mínimos están correctamente relacionados.
• El historial conserva parámetro, pendiente y coste antes de cada actualización.
• El dictamen diferencia los dos propósitos y reconoce el tamaño y los límites del dataset.
• La declaración sobre el uso de asistentes de IA está completa.
10. Material de consulta
Para realizar la actividad puedes utilizar los apuntes de la sesión y la documentación oficial de
NumPy y Matplotlib. Cualquier fragmento adaptado de otra fuente debe comprenderse, comprobarse
y reconocerse cuando corresponda.