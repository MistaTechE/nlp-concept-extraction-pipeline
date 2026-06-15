#main.py
from extraction import extract_pdf



text = extract_pdf("paper.pdf")
print(text[:500])