from typing import List
import os
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_document(doc: Document) -> List[Document]:
    """
    Applies type-aware chunking to a Document based on its source file extension.
    """
    source = doc.metadata.get("source", "")
    ext = os.path.splitext(source)[1].lower()

    if ext in ['.md', '.txt']:
        chunk_size = 400
        chunk_overlap = 40
    elif ext == '.pdf':
        chunk_size = 500
        chunk_overlap = 50
    else:
        chunk_size = 400
        chunk_overlap = 40

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    
    return splitter.split_documents([doc])
