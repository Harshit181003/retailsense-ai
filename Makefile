.PHONY: setup data train test api app all

setup:
	pip install -r requirements.txt
data:
	python -m src.generate_data
train:
	python -m src.train
test:
	python -m pytest -q
api:
	uvicorn api.main:app --reload
app:
	streamlit run app/streamlit_app.py
all: data train test
