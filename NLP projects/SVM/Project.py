import sys
import os

file_path = "C:\Users\LEADS\Documents\Scripts\Python_Scripts\AI\ML\NLP projects\SVM\Df.csv"  # Replace with the actual file path
directory = os.path.dirname(file_path)
sys.path.append(directory)

file_name = os.path.basename(file_path)
module_name = os.path.splitext(file_name)[0]

try:
    module = __import__(module_name)
    # Now you can use the imported module
    module.your_function()
except ModuleNotFoundError:
    print(f"Error: File not found at {file_path}")
finally:
    sys.path.remove(directory)