import sys
import subprocess

from log_config import get_logger


logger = get_logger(__name__)

def main():
    logger.info("Starting Aesthetic Analysis MVP Dashboard")
    try:
        # Lệnh chạy Streamlit web server
        subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"], check=True)
    except KeyboardInterrupt:
        logger.info("Aesthetic Analysis dashboard stopped by user")
    except subprocess.CalledProcessError as exc:
        logger.exception("Streamlit process exited with a non-zero code: %s", exc.returncode)
        raise
    except Exception:
        logger.exception("Unexpected error while starting dashboard")
        raise

if __name__ == "__main__":
    main()
