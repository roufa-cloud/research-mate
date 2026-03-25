import hashlib
from pathlib import Path
from config.settings import settings
from src.utils.logger import log


def validate_file_extension(file_dir):
    """ verifies if file has an allowed extension and
        return a bool """
    return file_dir.suffix.lower() in settings.ALLOWED_EXTENSIONS


def validate_file_size(file_dir):
    """ verifies if file size is within limits and 
        return a bool """
    max_bytes = settings.MAX_FILE_SIZE_MB*1024*1024
    file_size = file_dir.stat().st_size
    return file_size <= max_bytes


def get_file_hash(file_dir):
    """ Compute and return  SHA-256 hexadecimal hash string 
        for file at file_dir """
    sha256_hash = hashlib.sha256()
    with open(file_dir, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    
    return sha256_hash.hexdigest()


def save_uploaded_file(file_bytes, filename):
    """ Save file_bytes to upload directory and 
        returns file path or none if fails  """
    try:
        safe_name = Path(filename).name
        file_dir = settings.UPLOAD_DIR/safe_name
        with open(file_dir, "wb") as f:
            f.write(file_bytes)
        
        log.info(f"Saved uploaded file: {file_dir}")
        return file_dir
        
    except Exception as e:
        log.error(f"Failed to save file {filename}", exception=e)
        return None


def clean_upload_directory():
    """ deletes old files from upload directory and
     returns total count of removed files """
    try:
        del_count = 0
        for file_dir in settings.UPLOAD_DIR.glob("*"):
            if file_dir.is_file():
                file_dir.unlink()
                del_count += 1
        
        log.info(f"Cleaned {del_count} files from upload directory")
        return del_count
        
    except Exception as e:
        log.error("Failed to clean upload directory", exception=e)
        return 0


def get_file_info(file_dir):
    """ get file information returns a dictionary of file's metadata 
        and information  """
    stat = file_dir.stat()
    return {
        "name": file_dir.name,
        "size_bytes": stat.st_size,
        "size_mb": round(stat.st_size/(1024*1024), 2),
        "extension": file_dir.suffix,
        "hash": get_file_hash(file_dir),
    }

