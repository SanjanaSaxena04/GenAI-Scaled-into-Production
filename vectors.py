print("✅ vectors.py is freshly loaded")


print("✅ vectors.py is freshly loaded")

# vectors.py - Improved with better design principles

import os
import re
import logging
import hashlib
import time
import uuid
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from functools import wraps
from langchain_community.document_loaders import PyMuPDFLoader, PyPDFLoader
from langchain_community.document_loaders import UnstructuredPDFLoader


# Document processing imports with fallbacks
try:
    from langchain_huggingface import HuggingFaceEmbeddings
    print("✅ Imported HuggingFaceEmbeddings from langchain_huggingface")
except ImportError:
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        print("✅ Imported HuggingFaceEmbeddings from langchain_community")
    except ImportError:
        try:
            from langchain.embeddings import HuggingFaceEmbeddings
            print("✅ Imported HuggingFaceEmbeddings from langchain")
        except ImportError:
            HuggingFaceEmbeddings = None
            print("❌ Failed to import any HuggingFaceEmbeddings")

try:
    from langchain_huggingface import HuggingFaceEmbeddings
    print("✅ Imported HuggingFaceEmbeddings from langchain_huggingface")
except ImportError:
    HuggingFaceEmbeddings = None
    print("❌ Failed to import any HuggingFaceEmbeddings")


try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except ImportError:
    from langchain.text_splitter import RecursiveCharacterTextSplitter

try:
    from langchain_community.vectorstores import Qdrant
except ImportError:
    from langchain.vectorstores import Qdrant

from langchain.schema import Document

from qdrant_client import QdrantClient
from qdrant_client.http import models
from qdrant_client.models import Distance, VectorParams, PointStruct

try:
    import docx  # from python-docx
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False

try:
    import pptx  # from python-pptx
    PPTX_AVAILABLE = True
except ImportError:
    PPTX_AVAILABLE = False

from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
load_dotenv()

MAX_DOCUMENT_SIZE = 50 * 1024 * 1024  # 50MB
MAX_CHUNKS_PER_DOCUMENT = 1000
MAX_PROCESSING_TIME = 300  # 5 minutes
ALLOWED_FILE_TYPES = {'.pdf', '.txt', '.docx', '.pptx'}

class SecurityError(Exception):
    """Custom exception for security-related errors"""
    pass

def retry_on_failure(max_retries=3, delay=1):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if attempt == max_retries - 1:
                        raise e
                    logger.warning(f"Attempt {attempt + 1} failed: {e}. Retrying in {delay}s...")
                    time.sleep(delay * (attempt + 1))
            return None
        return wrapper
    return decorator

def validate_file_security(file_path: str) -> Tuple[bool, str]:
    try:
        path = Path(file_path)

        if not path.exists():
            return False, "File does not exist"

        file_size = path.stat().st_size
        if file_size > MAX_DOCUMENT_SIZE:
            return False, f"File too large: {file_size / (1024*1024):.1f}MB > {MAX_DOCUMENT_SIZE / (1024*1024)}MB"

        if path.suffix.lower() not in ALLOWED_FILE_TYPES:
            return False, f"File type not allowed: {path.suffix}"

        if any(pattern in path.name.lower() for pattern in ['../', '..\\', '<script', 'javascript:']):
            return False, "Suspicious file name detected"

        return True, "File validation passed"

    except Exception as e:
        return False, f"Validation error: {str(e)}"
from sentence_transformers import SentenceTransformer
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Replace this with your actual constant
MAX_CHUNKS_PER_DOCUMENT = 100  

class EmbeddingsManager:
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str = "cpu",
        encode_kwargs: dict = None,
        qdrant_url: str = None,
        collection_name: str = None,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        max_chunks: int = MAX_CHUNKS_PER_DOCUMENT
    ):
        self.model_name = self._sanitize_model_name(model_name)
        self.device = device.lower() if device.lower() in ["cpu", "cuda"] else "cpu"
        self.encode_kwargs = encode_kwargs if encode_kwargs else {"normalize_embeddings": True}
        self.qdrant_url = qdrant_url if qdrant_url else os.getenv('QDRANT_URL')

        self.collection_name = (
            self._sanitize_collection_name(collection_name)
            if collection_name else f"doc_collection_{str(uuid.uuid4())[:8]}"
        )

        self.api_key = os.getenv('QDRANT_API_KEY')

        self.chunk_size = max(100, min(chunk_size, 2000))
        self.chunk_overlap = max(0, min(chunk_overlap, self.chunk_size // 2))
        self.max_chunks = max_chunks

        self.stats = {
            'documents_processed': 0,
            'total_chunks_created': 0,
            'processing_time': 0,
            'errors_encountered': 0
        }

        self._validate_config()
        self._initialize_components()

    def _sanitize_model_name(self, model_name: str) -> str:
        sanitized = re.sub(r'[^a-zA-Z0-9\-_/]', '', model_name)
        return sanitized if sanitized else "sentence-transformers/all-MiniLM-L6-v2"

    def _sanitize_collection_name(self, collection_name: str) -> str:
        sanitized = re.sub(r'[^a-zA-Z0-9_\-]', '_', collection_name)
        return sanitized[:64]

    def _validate_config(self) -> None:
        if not self.qdrant_url:
            raise ValueError("QDRANT_URL must be provided in environment variables")

        if not self.api_key:
            logger.warning("QDRANT_API_KEY not found - attempting anonymous connection")

        if not (self.qdrant_url.startswith('http://') or self.qdrant_url.startswith('https://')):
            raise ValueError("QDRANT_URL must be a valid HTTP/HTTPS URL")

    @retry_on_failure(max_retries=3)
    def _initialize_components(self) -> None:
        self._initialize_qdrant_client()
        self._initialize_embeddings()
        self._initialize_text_splitter()
        self._initialize_collection()

    def _initialize_qdrant_client(self) -> None:
        try:
            self.qdrant_client = QdrantClient(
                url=self.qdrant_url,
                api_key=self.api_key,
                timeout=30,
                prefer_grpc=False
            )

            collections = self.qdrant_client.get_collections()
            logger.info(f"✅ Connected to Qdrant: {len(collections.collections)} collections found")

        except Exception as e:
            logger.error(f"❌ Qdrant connection failed: {e}")
            raise ConnectionError(f"Cannot connect to Qdrant at {self.qdrant_url}: {e}")

    def _initialize_embeddings(self) -> None:
        if HuggingFaceEmbeddings is None:
            raise RuntimeError("Failed to initialize any embedding model; ensure that 'langchain-huggingface' is installed.")
        
        try:
            # Create instance using the correctly imported HuggingFaceEmbeddings
            self.embeddings = HuggingFaceEmbeddings(
                model_name=self.model_name,
                model_kwargs={"device": self.device},
                encode_kwargs=self.encode_kwargs,
            )
            logger.info(f"✅ Initialized embedding model: {self.model_name} on {self.device}")
        except Exception as e:
            logger.warning(f"❌ Primary model failed: {e}. Trying fallback...")
            try:
                self.embeddings = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2",
                    model_kwargs={"device": "cpu"},
                    encode_kwargs={"normalize_embeddings": True},
                )
                logger.info("✅ Using fallback model: all-MiniLM-L6-v2 on CPU")
            except Exception as fallback_error:
                logger.error(f"❌ All embedding models failed: {fallback_error}")
                raise RuntimeError(f"All embedding models failed: {fallback_error}")

    def _initialize_text_splitter(self) -> None:
        try:
            self.text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap
            )
            logger.info(f"✅ Text splitter initialized: {self.chunk_size} chars, {self.chunk_overlap} overlap")

        except Exception as e:
            logger.error(f"❌ Failed to initialize text splitter: {e}")
            raise RuntimeError("Text splitter initialization failed.")

    def _initialize_collection(self) -> None:
        """Initialize or verify collection with improved error handling"""
        try:
            collections = self.qdrant_client.get_collections().collections
            collection_exists = any(col.name == self.collection_name for col in collections)
            
            if not collection_exists:
                vector_config = VectorParams(
                    size=384,  # BGE-small-en size
                    distance=Distance.COSINE
                )
                self.qdrant_client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=vector_config
                )
                logger.info(f"Created collection: {self.collection_name}")
            else:
                logger.info(f"Using existing collection: {self.collection_name}")
                
        except Exception as e:
            raise ConnectionError(f"Collection initialization failed: {e}")

    def _load_pdf_document(self, file_path: str) -> List[Document]:
        """Load PDF with multiple fallback methods"""
        loaders = []
        
        # Add PyMuPDFLoader if available (best for most PDFs)
        if PyMuPDFLoader:
            loaders.append({"loader_class": PyMuPDFLoader, "name": "PyMuPDFLoader", "params": {}})
        
        # Add standard loaders
        loaders.extend([
            {"loader_class": PyPDFLoader, "name": "PyPDFLoader", "params": {}},
            {"loader_class": UnstructuredPDFLoader, "name": "UnstructuredPDFLoader", "params": {"strategy": "auto"}}
        ])
        
        for loader_config in loaders:
            try:
                loader = loader_config["loader_class"](str(file_path), **loader_config["params"])
                documents = loader.load()

                if documents and any(doc.page_content.strip() for doc in documents):
                    logger.info(f"PDF loaded with {loader_config['name']}: {len(documents)} pages")
                    return documents

            except Exception as e:
                logger.warning(f"{loader_config['name']} failed: {e}")
                continue

        raise ValueError("All PDF loaders failed - file may be corrupted, scanned, or encrypted")
    def _load_docx_document(self, file_path: str) -> List[Document]:
        """Load DOCX with improved error handling"""
        if not DOCX_AVAILABLE:
            raise ImportError("python-docx required: pip install python-docx")
        
        try:
            from docx import Document as DocxDocument
            doc = DocxDocument(str(file_path))
            
            content_parts = []
            
            # Extract paragraphs
            for para in doc.paragraphs:
                text = para.text.strip()
                if text and len(text) > 10:  # Filter very short paragraphs
                    content_parts.append(text)
            
            # Extract tables
            for table in doc.tables:
                for row in table.rows:
                    row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                    if row_text:
                        content_parts.append(row_text)
            
            if not content_parts:
                raise ValueError("No readable content found in DOCX")
            
            combined_text = "\n\n".join(content_parts)
            return [Document(
                page_content=combined_text,
                metadata={"source": str(file_path), "page": 1, "doc_type": "docx"}
            )]
            
        except Exception as e:
            raise ValueError(f"DOCX processing error: {e}")

    def _load_pptx_document(self, file_path: str) -> List[Document]:
        """Load PPTX with slide-by-slide processing"""
        if not PPTX_AVAILABLE:
            raise ImportError("python-pptx required: pip install python-pptx")
        
        try:
            from pptx import Presentation
            ppt = Presentation(str(file_path))
            documents = []
            
            for slide_num, slide in enumerate(ppt.slides, 1):
                slide_text = []
                
                for shape in slide.shapes:
                    if hasattr(shape, "text") and shape.text.strip():
                        slide_text.append(shape.text.strip())
                
                if slide_text:
                    combined_text = "\n\n".join(slide_text)
                    if len(combined_text.strip()) > 20:  # Filter very short slides
                        documents.append(Document(
                            page_content=combined_text,
                            metadata={
                                "source": str(file_path),
                                "page": slide_num,
                                "slide_number": slide_num,
                                "doc_type": "pptx"
                            }
                        ))
            
            if not documents:
                raise ValueError("No readable slides found in PPTX")
            
            logger.info(f"PPTX loaded: {len(documents)} slides")
            return documents
            
        except Exception as e:
            raise ValueError(f"PPTX processing error: {e}")

    def _load_txt_document(self, file_path: str) -> List[Document]:
        """Load text file with encoding detection"""
        encodings = ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252', 'iso-8859-1']
        
        for encoding in encodings:
            try:
                with open(file_path, "r", encoding=encoding) as file:
                    content = file.read()
                
                if not content.strip():
                    raise ValueError("Text file is empty")
                
                # Basic content validation
                if len(content) < 50:
                    raise ValueError("Text file too short (minimum 50 characters)")
                
                return [Document(
                    page_content=content,
                    metadata={"source": str(file_path), "page": 1, "doc_type": "txt", "encoding": encoding}
                )]
                
            except UnicodeDecodeError:
                continue
            except Exception as e:
                raise ValueError(f"TXT processing error: {e}")
        
        raise ValueError("Could not decode text file with any common encoding")

    def _load_document(self, file_path: str) -> List[Document]:
        """Load document with security validation and type detection"""
        
        # Security validation
        is_valid, message = validate_file_security(file_path)
        if not is_valid:
            raise SecurityError(f"File validation failed: {message}")
        
        path = Path(file_path)
        extension = path.suffix.lower()
        
        # Document type mapping
        loaders = {
            ".pdf": self._load_pdf_document,
            ".docx": self._load_docx_document,
            ".pptx": self._load_pptx_document,
            ".txt": self._load_txt_document
        }
        
        if extension not in loaders:
            raise ValueError(f"Unsupported file type: {extension}")
        
        try:
            start_time = time.time()
            documents = loaders[extension](str(file_path))
            processing_time = time.time() - start_time
            
            if processing_time > MAX_PROCESSING_TIME:
                raise TimeoutError(f"Document processing timeout: {processing_time:.1f}s > {MAX_PROCESSING_TIME}s")
            
            # Filter empty documents
            documents = [doc for doc in documents if doc.page_content.strip()]
            
            if not documents:
                raise ValueError("No valid content extracted from document")
            
            logger.info(f"Document loaded: {len(documents)} sections in {processing_time:.2f}s")
            return documents
            
        except Exception as e:
            self.stats['errors_encountered'] += 1
            raise ValueError(f"Document loading failed: {e}")

    def _clean_and_validate_text(self, text: str) -> str:
        """Enhanced text cleaning with security measures"""
        if not text or not text.strip():
            return ""
        
        try:
            # Remove potential security threats
            text = re.sub(r'<script[^>]*>.*?</script>', '[SCRIPT_REMOVED]', text, flags=re.IGNORECASE | re.DOTALL)
            text = re.sub(r'javascript:', '[JS_REMOVED]', text, flags=re.IGNORECASE)
            
            # Basic PII detection and masking
            text = re.sub(r'\b\d{3}[-.\s]?\d{2}[-.\s]?\d{4}\b', '[SSN]', text)
            text = re.sub(r'\b\d{4}[-.\s]?\d{4}[-.\s]?\d{4}[-.\s]?\d{4}\b', '[CARD]', text)
            text = re.sub(r'\b\d{10,11}\b', '[PHONE]', text)
            
            # Clean excessive whitespace
            text = re.sub(r'\s+', ' ', text)
            text = text.strip()
            
            return text
            
        except Exception as e:
            logger.warning(f"Text cleaning failed: {e}")
            return text

    def _enhance_metadata(self, splits: List[Document], file_path: str) -> List[Document]:
        """Enhanced metadata with hash and validation"""
        path = Path(file_path)
        
        # Calculate file hash for uniqueness
        with open(file_path, 'rb') as f:
            file_hash = hashlib.md5(f.read()).hexdigest()
        
        enhanced_splits = []
        for i, split in enumerate(splits):
            # Skip very short chunks
            if len(split.page_content.strip()) < 100:
                continue
            
            # Clean content
            clean_content = self._clean_and_validate_text(split.page_content)
            if not clean_content:
                continue
            
            # Enhanced metadata
            split.page_content = clean_content
            split.metadata.update({
                "file_name": path.name,
                "file_type": path.suffix.lower(),
                "file_hash": file_hash,
                "source": str(path.absolute()),
                "page": split.metadata.get('page', (i // 3 + 1)),
                "chunk_id": i,
                "chunk_size": len(clean_content),
                "word_count": len(clean_content.split()),
                "processing_timestamp": time.time()
            })
            
            enhanced_splits.append(split)
        
        return enhanced_splits

    def process_document(self, file_path: str) -> str:
        """Process document and create embeddings"""
        try:
            start_time = time.time()
            
            # Load document
            documents = self._load_document(file_path)
            
            # Split into chunks
            all_splits = []
            for doc in documents:
                splits = self.text_splitter.split_documents([doc])
                all_splits.extend(splits)
            
            # Limit chunks if needed
            if len(all_splits) > self.max_chunks:
                logger.warning(f"Limiting chunks from {len(all_splits)} to {self.max_chunks}")
                all_splits = all_splits[:self.max_chunks]
            
            # Enhance metadata and clean text
            enhanced_splits = self._enhance_metadata(all_splits, file_path)
            
            if not enhanced_splits:
                raise ValueError("No valid chunks created from document")
            
            # Create embeddings
            texts = [split.page_content for split in enhanced_splits]
            vectors = self.embeddings.embed_documents(texts)
            
            # Create points for Qdrant
            points = []
            for i, (split, vector) in enumerate(zip(enhanced_splits, vectors)):
                points.append(PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vector,
                    payload={
                        "page_content": split.page_content,
                        **split.metadata
                    }
                ))
            
            # Upload to Qdrant
            self.qdrant_client.upsert(
                collection_name=self.collection_name,
                points=points
            )
            
            # Update stats
            processing_time = time.time() - start_time
            self.stats['documents_processed'] += 1
            self.stats['total_chunks_created'] += len(enhanced_splits)
            self.stats['processing_time'] += processing_time
            
            success_message = self._generate_success_message(file_path, enhanced_splits, processing_time)
            logger.info(f"Document processed successfully: {file_path}")
            
            return success_message
            
        except Exception as e:
            self.stats['errors_encountered'] += 1
            logger.error(f"Processing error for {file_path}: {e}")
            raise e

    def _generate_success_message(self, file_path: str, splits: List[Document], processing_time: float) -> str:
        """Generate detailed success message"""
        file_name = Path(file_path).name
        total_chunks = len(splits)
        avg_chunk_size = sum(len(split.page_content) for split in splits) / len(splits)
        total_words = sum(split.metadata.get('word_count', 0) for split in splits)
        
        return (
            f"✅ Successfully processed '{file_name}'!\n\n"
            f"📊 Processing Summary:\n"
            f"• Created {total_chunks} text chunks\n"
            f"• Average chunk size: {avg_chunk_size:.0f} characters\n"
            f"• Total words processed: {total_words}\n"
            f"• Processing time: {processing_time:.2f} seconds\n"
            f"• Collection: {self.collection_name}\n"
            f"• Security validation: Passed"
        )

    def get_stats(self) -> Dict[str, Any]:
        """Get processing statistics"""
        return {
            **self.stats,
            "collection_name": self.collection_name,
            "max_chunks_limit": self.max_chunks,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap
        }

    def clear_collection(self) -> None:
        """Safely clear collection"""
        try:
            self.qdrant_client.delete_collection(self.collection_name)
            self._initialize_collection()
            logger.info(f"Collection cleared: {self.collection_name}")
        except Exception as e:
            logger.error(f"Failed to clear collection: {e}")
            raise

class SecurityError(Exception):
    """Custom exception for security-related errors"""
    pass