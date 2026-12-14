import re
import subprocess
import tempfile
from pathlib import Path


def validate_oss_prefix(prefix):
    if prefix and (not isinstance(prefix, str)
                   or not re.fullmatch(r'oss://[A-Za-z0-9][A-Za-z0-9._-]*(?:/[^\s]*)?', prefix)):
        raise ValueError('eval_oss_prefix must be null or an OSS URI')


class OSSImageStore:
    def upload_image(self, image, destination):
        validate_oss_prefix(destination)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'image.jpg'
            image.save(path, format='JPEG')
            subprocess.run(['ossutil', 'cp', '-f', str(path), destination],
                           check=True, capture_output=True, text=True)
        return destination


def init_oss_manager(config):
    prefix = getattr(config, 'eval_oss_prefix', None)
    validate_oss_prefix(prefix)
    return OSSImageStore() if prefix else None
