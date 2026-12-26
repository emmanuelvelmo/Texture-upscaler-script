import io # Manejo de flujos en memoria para exportar modelo ONNX
import pathlib # Manejo moderno de rutas de archivos y directorios
import warnings # Supresión de advertencias en terminal
import cv2 # OpenCV: lectura y escritura de imágenes
import numpy # Operaciones con arrays numéricos para el reescalado
import torch # Exportación del modelo PyTorch a formato ONNX
import spandrel # Carga automática de arquitecturas de modelos (.pth)
import onnxruntime # Ejecución de modelos en GPU CUDA, DirectML o CPU

warnings.filterwarnings("ignore") # Ocultar advertencias de PyTorch y Spandrel en consola
onnxruntime.set_default_logger_severity(3) # Limitar logs de ONNX Runtime únicamente a errores críticos

# VARIABLES
extensiones_lista = ['png'] # Lista de formatos de imagen soportados
directorio_entrada = "" # Directorio ingresado por el usuario
ruta_script = pathlib.Path(__file__).resolve().parent # Directorio absoluto del script
ruta_modelo = None # Ruta del archivo pth encontrado
sesion_upscaler = None # Sesión de inferencia ONNX cargada
nombre_entrada = "" # Nombre del nodo de entrada del modelo ONNX
dispositivo_activo = "" # Nombre del proveedor de ejecución cargado
tamano_bloque = 64 # Tamaño fijo del bloque para compatibilidad con DySample
solapamiento_bloque = 8 # Margen de solapamiento entre bloques para evitar costuras

# FUNCIONES
# Ejecuta inferencia ONNX sobre un bloque RGB de tamaño fijo 64x64
def procesar_bloque_onnx(bloque_rgb):
    global sesion_upscaler, nombre_entrada
    
    # Normalizar valores a rango 0-1 en formato float32
    array_bloque = bloque_rgb.astype(numpy.float32) / 255.0
    
    # Reordenar dimensiones de (alto, ancho, canales) a (1, canales, alto, ancho)
    array_bloque = numpy.expand_dims(numpy.transpose(array_bloque, (2, 0, 1)), axis = 0)
    
    # Ejecutar inferencia en GPU o CPU
    salida_modelo = sesion_upscaler.run(None, {nombre_entrada: array_bloque})[0]
    
    # Reordenar dimensiones de vuelta a (alto, ancho, canales)
    bloque_salida = numpy.transpose(numpy.squeeze(salida_modelo, axis = 0), (1, 2, 0))
    
    # Desnormalizar y limitar valores a rango 0-255
    return numpy.clip(bloque_salida * 255.0, 0, 255).astype(numpy.uint8)

# Reconstruye una imagen RGB completa dividiéndola en bloques de 64x64 con solapamiento
def inferencia_por_bloques(imagen_rgb):
    global tamano_bloque, solapamiento_bloque
    
    alto_orig, ancho_orig = imagen_rgb.shape[:2] # Obtener dimensiones originales
    paso_val = tamano_bloque - (solapamiento_bloque * 2) # Área útil por bloque sin bordes
    
    # Rellenar imagen con bordes reflejados para cubrir múltiplos exactos de bloques
    pad_sup = solapamiento_bloque
    pad_izq = solapamiento_bloque
    pad_inf = (paso_val - (alto_orig % paso_val)) % paso_val + solapamiento_bloque
    pad_der = (paso_val - (ancho_orig % paso_val)) % paso_val + solapamiento_bloque
    
    imagen_rellena = cv2.copyMakeBorder(imagen_rgb, pad_sup, pad_inf, pad_izq, pad_der, cv2.BORDER_REFLECT_101)
    alto_relleno, ancho_relleno = imagen_rellena.shape[:2]
    
    # Crear lienzo vacío a escala 4x para ensamblar los bloques procesados
    lienzo_4x = numpy.zeros((alto_relleno * 4, ancho_relleno * 4, 3), dtype = numpy.uint8)
    
    # Recorrer la imagen en bloques de 64x64
    for y_val in range(0, alto_relleno - tamano_bloque + 1, paso_val):
        for x_val in range(0, ancho_relleno - tamano_bloque + 1, paso_val):
            bloque_entrada = imagen_rellena[y_val : y_val + tamano_bloque, x_val : x_val + tamano_bloque]
            bloque_4x = procesar_bloque_onnx(bloque_entrada)
            
            # Calcular coordenadas internas recortando el solapamiento para evitar bordes
            recorte_4x = solapamiento_bloque * 4
            dest_y1 = (y_val + solapamiento_bloque) * 4
            dest_y2 = (y_val + tamano_bloque - solapamiento_bloque) * 4
            dest_x1 = (x_val + solapamiento_bloque) * 4
            dest_x2 = (x_val + tamano_bloque - solapamiento_bloque) * 4
            
            lienzo_4x[dest_y1 : dest_y2, dest_x1 : dest_x2] = bloque_4x[recorte_4x : tamano_bloque * 4 - recorte_4x, recorte_4x : tamano_bloque * 4 - recorte_4x]
    
    # Recortar el área correspondiente a la imagen original sin el relleno
    inicio_y = pad_sup * 4
    inicio_x = pad_izq * 4
    return lienzo_4x[inicio_y : inicio_y + (alto_orig * 4), inicio_x : inicio_x + (ancho_orig * 4)]

# Aplica el modelo de upscaling conservando transparencia y ajusta el resultado a escala 2x
def reescalar_imagen(imagen_val):
    alto_orig, ancho_orig = imagen_val.shape[:2] # Obtener dimensiones originales de la imagen
    nuevo_ancho = ancho_orig * 2 # Ancho final 2x
    nuevo_alto = alto_orig * 2 # Alto final 2x
    
    # Verificar si la imagen tiene canal alfa (4 canales BGRA)
    if len(imagen_val.shape) == 3 and imagen_val.shape[2] == 4:
        imagen_bgr = imagen_val[:, :, :3]
        canal_alfa = imagen_val[:, :, 3]
        
        imagen_rgb = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB)
        imagen_4x_rgb = inferencia_por_bloques(imagen_rgb)
        imagen_4x_bgr = cv2.cvtColor(imagen_4x_rgb, cv2.COLOR_RGB2BGR)
        
        # Redimensionar color y canal alfa a 2x
        imagen_2x_bgr = cv2.resize(imagen_4x_bgr, (nuevo_ancho, nuevo_alto), interpolation = cv2.INTER_AREA)
        alfa_2x = cv2.resize(canal_alfa, (nuevo_ancho, nuevo_alto), interpolation = cv2.INTER_LINEAR)
        
        return numpy.dstack((imagen_2x_bgr, alfa_2x))
    else:
        imagen_rgb = cv2.cvtColor(imagen_val, cv2.COLOR_BGR2RGB)
        imagen_4x_rgb = inferencia_por_bloques(imagen_rgb)
        imagen_4x_bgr = cv2.cvtColor(imagen_4x_rgb, cv2.COLOR_RGB2BGR)
        
        return cv2.resize(imagen_4x_bgr, (nuevo_ancho, nuevo_alto), interpolation = cv2.INTER_AREA)

# Recorre el directorio reescalando imágenes PNG y reemplazando originales
def procesar_directorio_imagenes():
    global extensiones_lista, directorio_entrada
    
    # Mostrar separador visual para inicio de resultados
    print("-" * 36)
    
    cont_archivos = 0 # Contador de archivos procesados
    cont_errores = 0 # Contador de archivos con error
    archivos_lista = [] # Lista para almacenar rutas de imágenes encontradas
    
    # Recopilar rutas de imágenes en el directorio recursivamente
    for extension_val in extensiones_lista:
        for archivo_iter in pathlib.Path(directorio_entrada).rglob(f'*.{extension_val}'):
            if archivo_iter.is_file():
                archivos_lista.append(archivo_iter)
    
    # Procesar cada imagen recopilada
    for archivo_dir in archivos_lista:
        try:
            # Cargar imagen desde archivo conservando canal alfa si existe
            imagen_val = cv2.imread(str(archivo_dir), cv2.IMREAD_UNCHANGED)
            
            # Verificar que la imagen se cargó correctamente
            if imagen_val is None:
                raise ValueError("Image could not be loaded")
            
            # Aplicar modelo de upscaling a la imagen
            imagen_reescalada = reescalar_imagen(imagen_val)
            
            # Construir ruta temporal para guardar sin comprometer el original
            ruta_temporal = archivo_dir.with_name(f"{archivo_dir.stem}_temp{archivo_dir.suffix}")

            # Guardar imagen reescalada en formato PNG con compresión máxima sin pérdida
            if not cv2.imwrite(str(ruta_temporal), imagen_reescalada, [cv2.IMWRITE_PNG_COMPRESSION, 9]):
                raise IOError("Failed to write temporary PNG")
            
            archivo_dir.unlink() # Eliminar archivo original
            ruta_temporal.rename(archivo_dir) # Renombrar temporal al nombre original
            
            # Mostrar archivo procesado
            print(str(archivo_dir))
            
            cont_archivos += 1 # Aumentar el contador de archivos
        except Exception as e:
            # Mostrar error en la misma línea del archivo y continuar
            print(f"Error: {archivo_dir}")
            
            cont_errores += 1 # Aumentar el contador de errores
    
    # En caso de no procesar ninguna imagen
    if cont_archivos == 0 and cont_errores == 0:
        print("No images processed")
    
    # Mostrar separador final
    print("-" * 36 + "\n")

# Busca el archivo pth, lo convierte en memoria y crea la sesión en Cuda, DirectML o CPU
def cargar_modelo():
    global ruta_modelo, nombre_entrada, dispositivo_activo, tamano_bloque
    
    # Buscar el primer archivo pth en el directorio del script (no recursivo)
    for archivo_iter in ruta_script.glob('*.pth'):
        ruta_modelo = archivo_iter
        
        break # Cierra el ciclo For
    
    # Verificar que se encontró el archivo del modelo
    if ruta_modelo is None:
        return None
    
    # Cargar modelo y detectar arquitectura automáticamente
    descriptor_modelo = spandrel.ModelLoader().load_from_file(str(ruta_modelo))
    modelo_pytorch = descriptor_modelo.model.eval().cpu()
    
    # Exportar modelo a formato ONNX en memoria con tamaño fijo de bloque
    buffer_onnx = io.BytesIO()
    entrada_prueba = torch.randn(1, 3, tamano_bloque, tamano_bloque)
    torch.onnx.export(modelo_pytorch, entrada_prueba, buffer_onnx, input_names = ['input'], output_names = ['output'], opset_version = 17, dynamo = False)
    
    # Filtrar proveedores disponibles en el sistema según prioridad (Nvidia, AMD, CPU)
    proveedores_disponibles = onnxruntime.get_available_providers()
    proveedores_prioridad = ['CUDAExecutionProvider', 'DmlExecutionProvider', 'CPUExecutionProvider']
    proveedores_lista = [p for p in proveedores_prioridad if p in proveedores_disponibles]
    
    # Crear sesión de inferencia con los proveedores compatibles
    sesion_cargada = onnxruntime.InferenceSession(buffer_onnx.getvalue(), providers = proveedores_lista)
    nombre_entrada = sesion_cargada.get_inputs()[0].name
    
    # Identificar el proveedor activo asignado por la sesión
    proveedor_actual = sesion_cargada.get_providers()[0]
    if proveedor_actual == 'CUDAExecutionProvider':
        dispositivo_activo = "Cuda"
    elif proveedor_actual == 'DmlExecutionProvider':
        dispositivo_activo = "DirectML"
    else:
        dispositivo_activo = "CPU"
    return sesion_cargada

# PUNTO DE PARTIDA
# Cargar modelo de upscaling al inicio
try:
    sesion_upscaler = cargar_modelo()
except Exception as e:
    sesion_upscaler = None

# Verificar que el modelo se cargó correctamente
if sesion_upscaler is None:
    print("Model file not found")
    # Detener el programa
    input()
else:
    # Mostrar dispositivo activo y salto de línea previo al bucle
    print(f"{dispositivo_activo}\n")
    # Bucle principal del programa
    while True:
        try:
            # Solicitar directorio de entrada
            while True:
                directorio_entrada = input("Enter directory: ").strip('"\'')
                # Verificar que el directorio exista
                if not pathlib.Path(directorio_entrada).exists():
                    print("Wrong directory\n")
                else:
                    break
            # Ejecutar reescalado de imágenes en el directorio
            procesar_directorio_imagenes()
        except Exception as e:
            print(f"Error: {e}\n")