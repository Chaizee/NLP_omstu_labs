import torch
from transformers import AutoModel
from docx import Document
from sentence_transformers import sentence_transformer
import re
import chromadb

DOCX_PATH = "constitutionrf.docx"
model_name = "cointegrated/rubert-tiny2"
CHROMA_DIR = "./chroma_db"
