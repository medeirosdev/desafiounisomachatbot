# run_app.py
import streamlit.web.cli as stcli
import sys
import os

def get_app_path():
    if getattr(sys, 'frozen', False):
        # Se 'congelado', estamos a executar a partir do .exe.
        # No modo --onedir, o .exe está em dist/ChatbotUnisoma/
        # e o app.py foi adicionado para '.' (o mesmo diretório).
        app_dir = os.path.dirname(sys.executable)
        return os.path.join(app_dir, 'app.py')
    else:
        # Se a executar como um script .py.
        return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'app.py')

if __name__ == "__main__":
    app_path = get_app_path()
    
    sys.argv = [
        "streamlit", "run", app_path,
        "--global.developmentMode", "false",
        "--server.port", "8501",
        "--server.headless", "true",
        "--server.runOnSave", "false",
        "--browser.gatherUsageStats", "false"
    ]
    
    sys.exit(stcli.main())

