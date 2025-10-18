1. Criação do ambiente virtual

Windows:

text
python -m venv venv
venv\Scripts\activate
Linux/Mac:

text
python3 -m venv venv
source venv/bin/activate
2. Instalar as dependências

text
pip install -r requirements.txt
3. (Opcional) Gerar o executável (.exe) depois do desenvolvimento

text
pip install pyinstaller
pyinstaller --noconfirm --onefile --add-data "data;data" app.py
(Ajuste "data;data" conforme subpasta dos arquivos, se necessário)



pyinstaller --onefile --noconsole --name "ChatbotUnisoma" --add-data "app.py:." --add-data "utils.py:." run_app.py