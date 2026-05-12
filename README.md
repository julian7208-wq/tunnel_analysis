# Análisis de Esfuerzos en Excavaciones Circulares
### Solución de Kirsch · Criterio Hoek-Brown · GRC/SCC · Simulación Monte Carlo

Aplicación web desarrollada con **Streamlit** para el análisis completo de esfuerzos
y estabilidad alrededor de excavaciones circulares en macizo rocoso.

---

## Módulos incluidos

| Módulo | Descripción |
|---|---|
| **Kirsch (1898)** | Distribución radial de σᵣ, σθ, τᵣθ y mapa 2D de esfuerzos |
| **Hoek-Brown (2002)** | Resistencia del macizo: mb, s, a, σcm, σtm, Erm |
| **Zona plástica** | Radio plástico rₚ (Carranza-Torres, 2004); clasificación de daño |
| **GRC / SCC** | Punto de equilibrio macizo-soporte |
| **Monte Carlo** | N simulaciones probabilísticas; histograma, CDF, tornado de sensibilidad |
| **Exportación** | Excel (5 hojas) + ZIP con los 10 gráficos en PNG |

---

## Ejecución local

### 1. Requisitos previos
- Python 3.9 o superior
- pip actualizado

### 2. Instalar dependencias
```bash
pip install -r requirements.txt
```

### 3. Arrancar la aplicación
```bash
py -m streamlit run app.py
```

> En sistemas Linux/macOS puede usarse `python -m streamlit run app.py`

La aplicación se abrirá automáticamente en el navegador en:
```
http://localhost:8501
```

---

## Despliegue en Streamlit Community Cloud (gratuito)

### Paso 1 – Repositorio en GitHub
1. Crea un repositorio nuevo en [github.com](https://github.com)
2. Sube los tres archivos: `app.py`, `requirements.txt`, `README.md`

### Paso 2 – Conectar con Streamlit Cloud
1. Ve a [share.streamlit.io](https://share.streamlit.io) e inicia sesión con tu cuenta de GitHub
2. Haz clic en **"New app"**
3. Selecciona el repositorio y la rama
4. En **"Main file path"** escribe: `app.py`
5. Haz clic en **"Deploy"**

### Paso 3 – URL pública
Una vez desplegada, la URL tendrá el formato:
```
https://<tu-usuario>.streamlit.app
```

> El despliegue tarda aproximadamente 2–4 minutos la primera vez.

---

## Archivos del proyecto

```
app_web_tunnel_analysis/
├── app.py              ← Aplicación web completa (frontend + backend)
├── requirements.txt    ← Dependencias Python mínimas
└── README.md           ← Este archivo
```

---

## Referencias bibliográficas

- **Kirsch, G.** (1898). Die Theorie der Elastizität und die Bedürfnisse der Festigkeitslehre. *VDI*, 42, 797–807.
- **Hoek, E. & Brown, E.T.** (2002). Hoek-Brown failure criterion – 2002 edition. *NARMS-TAC*, 267–273.
- **Carranza-Torres, C.** (2004). Elasto-plastic solution of tunnel problems using the generalized form of the Hoek-Brown criterion. *ISRM*, 8(2), 52–68.
- **Hoek, E. & Diederichs, M.S.** (2006). Empirical estimation of rock mass modulus. *International Journal of Rock Mechanics and Mining Sciences*, 43, 203–215.
- **Brady, B.H.G. & Brown, E.T.** (2004). *Rock Mechanics for Underground Mining*. 3rd ed. Kluwer Academic Publishers.

---

*Desarrollado por J.A.C.*
