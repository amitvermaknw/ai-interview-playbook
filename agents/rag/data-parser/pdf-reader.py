from docling.document_converter import DocumentConverter


converter = DocumentConverter()

result = converter.convert(
    "database_runbook.pdf"
)

document = result.document

markdown = document.export_to_markdown()

print(markdown)