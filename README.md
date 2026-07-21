# Sistema Inteligente para el Analisis Automatizado y Exploratorio de Datos

Aplicacion en Streamlit para cargar archivos CSV/XLSX, limpiar datos tabulares,
detectar tipos de variables, generar analisis exploratorio, ejecutar modelos
automaticos de clustering/outliers y producir conclusiones en lenguaje natural.

## Estructura

```text
sistema_analisis_datos/
├── app.py
├── data_processor.py
├── analyzer.py
├── ai_engine.py
├── visualizer.py
├── requirements.txt
└── README.md
```

## Ejecucion en Visual Studio Code

```powershell
cd "C:\Users\Admin\Documents\Chris 2\sistema_analisis_datos"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

Si PowerShell bloquea la activacion del entorno virtual, ejecuta VS Code como
terminal integrada de confianza o usa:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```
