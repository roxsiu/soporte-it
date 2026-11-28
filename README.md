# 🛠️ Sara — Agente Inteligente de Soporte TI Nivel 1 (RAG)

Sistema de resolución autónoma de tickets de soporte técnico para **NovaTech Solutions S.A.C.** Utiliza una arquitectura de Generación Aumentada por Recuperación (RAG) combinada con un agente inteligente capaz de buscar soluciones en documentación interna, registrar tickets, enviar notificaciones y escalar casos complejos a Nivel 2.

## Arquitectura y Capacidades

```text
Usuario → Streamlit Chat → Agente LangChain → Herramientas
                                   │
                           ┌───────┼───────┐
                           │       │       │
                      Buscar en  Registrar  Escalar a
                      documentos  ticket    Nivel 2
                      (RAG)       + Email
                           │
                    ChromaDB ← PDFs de Soporte
```

- **Búsqueda documental (RAG):** Recupera procedimientos y soluciones paso a paso desde manuales técnicos en PDF indexados en ChromaDB.
- **Gestión de tickets:** Registra automáticamente los casos atendidos para seguimiento y trazabilidad.
- **Escalamiento y notificaciones:** Deriva incidentes fuera del alcance de Nivel 1 y dispara avisos por correo cuando corresponde.

## Stack Tecnológico

| Componente | Tecnología |
|---|---|
| Interfaz | Streamlit |
| Orquestación | LangChain |
| Base Vectorial | ChromaDB |
| LLM | OpenAI GPT-4o-mini |
| Embeddings | `text-embedding-3-small` |

## Requisitos

- Python 3.10 o superior
- Clave de API de OpenAI

## Instalación

### En GitHub Codespaces

1. Abre el repositorio en Codespaces.

2. Instala las dependencias:
   ```bash
   pip install -r requirements.txt
   ```

3. Configura tu API key de OpenAI:
   ```bash
   cp .env.example .env
   ```
   Abre el archivo `.env` y reemplaza `sk-tu-clave-aqui` con tu clave real.

4. Verifica que los manuales PDF estén en la carpeta `data/`:
   ```bash
   ls data/
   ```
   Deberías ver los manuales de soporte (`MAN-TI-001` a `MAN-TI-006`).

5. Ejecuta la aplicación:
   ```bash
   streamlit run app.py
   ```

### En local

1. Clona el repositorio:
   ```bash
   git clone https://github.com/roxsiu/soporte-it
   cd soporte-it
   ```

2. Crea y activa un entorno virtual:
   ```bash
   python -m venv venv
   source venv/bin/activate        # Linux/Mac
   # o bien: venv\Scripts\activate # Windows
   ```

3. Sigue los pasos 2 a 5 de la sección anterior.

## Estructura del Proyecto

```text
soporte-it/
├── app.py              ← Aplicación principal (Streamlit + RAG + Agente)
├── requirements.txt    ← Dependencias de Python
├── .env.example        ← Plantilla para la API key
├── .gitignore          ← Archivos excluidos de Git
├── README.md           ← Documentación del proyecto
├── data/               ← Manuales de soporte en PDF (fuente documental del RAG)
│   ├── MAN-TI-001_Contrasenas_y_Cuentas.pdf
│   ├── MAN-TI-002_VPN_GlobalProtect.pdf
│   ├── MAN-TI-003_Correo_Electronico.pdf
│   ├── MAN-TI-004_Impresoras_y_Perifericos.pdf
│   ├── MAN-TI-005_WiFi_y_Red_Corporativa.pdf
│   └── MAN-TI-006_Microsoft_365.pdf
├── chroma_db/          ← Base vectorial (generada en ejecución, excluida de Git)
└── tickets/            ← Tickets registrados (generados en ejecución, excluida de Git)
```

## Uso

1. Ingresa tu correo corporativo en el panel izquierdo.
2. Describe el incidente o consulta técnica en el chat.
3. El agente consultará los manuales internos y entregará una solución paso a paso.
4. El ticket quedará registrado y visible en el panel izquierdo para su seguimiento.
