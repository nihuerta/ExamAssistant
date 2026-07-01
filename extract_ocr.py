import os
import sys
import google.generativeai as genai
from dotenv import load_dotenv

# Cargar variables de entorno (API Key)
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("❌ Error: GEMINI_API_KEY no encontrada.")
    print("Asegúrate de tener un archivo .env en la raíz del proyecto con tu clave.")
    sys.exit(1)

genai.configure(api_key=api_key)

def extract_text_from_scanned_pdf(pdf_path):
    if not os.path.exists(pdf_path):
        print(f"❌ Archivo no encontrado: {pdf_path}")
        return

    print(f"📤 Subiendo archivo {os.path.basename(pdf_path)} a Gemini...")
    try:
        # Gemini permite subir archivos usando su API de Files
        uploaded_file = genai.upload_file(path=pdf_path, display_name=os.path.basename(pdf_path))
        print(f"✅ Archivo subido correctamente (URI: {uploaded_file.uri})")
        
        print("🔍 Solicitando extracción de texto (OCR)...")
        # Usamos gemini-1.5-flash que es rápido y soporta multimodalidad
        model = genai.GenerativeModel(model_name="gemini-1.5-flash")
        
        prompt = """Eres un sistema de OCR experto en exámenes de física y matemáticas.
        Tu tarea es transcribir todo el texto visible en este documento con la máxima precisión.
        
        INSTRUCCIONES IMPORTANTES:
        1. Transcribe todo el texto exacto.
        2. Escribe TODAS las fórmulas matemáticas y ecuaciones usando sintaxis LaTeX estándar (usa $ para inline y $$ para bloques).
        3. No intentes resolver el examen, solo extrae el texto y las fórmulas tal como están escritas."""
        
        response = model.generate_content([uploaded_file, prompt])
        
        extracted_text = response.text
        
        # Guardar el texto en la carpeta data/
        base_name = os.path.splitext(os.path.basename(pdf_path))[0]
        output_file = os.path.join(os.path.dirname(pdf_path), f"{base_name}_extraido.txt")
        
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(extracted_text)
            
        print(f"\n🎉 ¡Éxito! El texto ha sido extraído y guardado en: {output_file}")
        print("Ahora este archivo está en la carpeta data/ y puede ser leído por el Asistente RAG.")
        
    except Exception as e:
        print(f"\n❌ Error durante el procesamiento OCR: {e}")
        if "429" in str(e):
            print("👉 Esto significa que has agotado tu cuota gratuita de Gemini por hoy. Inténtalo más tarde o usa otra API Key.")

if __name__ == "__main__":
    # PDF por defecto si no se pasa por argumento
    target_pdf = r"c:\proyectos\TDA\data\FG final piedrabuena.pdf"
    
    if len(sys.argv) > 1:
        target_pdf = sys.argv[1]
        
    print("=== 🤖 Herramienta de OCR con Gemini ===")
    extract_text_from_scanned_pdf(target_pdf)
