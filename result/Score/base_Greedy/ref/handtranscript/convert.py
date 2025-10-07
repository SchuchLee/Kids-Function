import json
import os

def update_json_transcription(json_path, txt_path):
    """
    Replaces the 'transcription' list in a JSON file with a phoneme sequence 
    from a text file.

    Args:
        json_path (str): The path to the input JSON file.
        txt_path (str): The path to the input text file containing phonemes.
    """
    try:
        # Step 1: Read the phoneme sequence from the text file
        with open(txt_path, 'r', encoding='utf-8') as f:
            # Read the line, remove surrounding brackets and quotes, and split by comma
            phoneme_sequence = f.read().strip().replace("'", "").replace("[", "").replace("]", "").replace(" ", "").split(',')

        # Step 2: Read the JSON file
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # Step 3: Replace the "transcription" key's value with the new phoneme sequence
        data['transcription'] = phoneme_sequence

        # Step 4: Write the updated JSON data back to the same file
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2)

        print(f"Successfully updated 'transcription' in {json_path}")

    except FileNotFoundError:
        print("Error: One of the files was not found. Please check the paths.")
    except json.JSONDecodeError:
        print("Error: The JSON file is invalid.")
    except KeyError:
        print("Error: 'transcription' key not found in the JSON file.")
    except Exception as e:
        print(f"An unexpected error occurred: {e}")

# Define the base directory and file names
base_dir = "/home/lishuhe/DysfluentWFST/result/Score/base_Greedy/ref"
json_filename = "A00_JIT_shark.json"
txt_filename = "handtranscript/A00_JIT_shark.txt"

# Construct full file paths using os.path.join
json_file_path = os.path.join(base_dir, json_filename)
txt_file_path = os.path.join(base_dir, txt_filename)

# Call the function with the dynamically created paths
update_json_transcription(json_file_path, txt_file_path)