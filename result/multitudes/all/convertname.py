import os

def rename_specific_file_in_directories(directories):
    """
    Renames 'Blue_Belly_JMV.txt' to 'Blue_Belly_Lizard_JMV.txt'
    in a list of specified directories.

    Args:
        directories (list): A list of absolute paths to the directories to process.
    """
    old_filename = "Blue_Belly_JMV.txt"
    new_filename = "Blue_Belly_Lizard_JMV.txt"

    print(f"Attempting to rename '{old_filename}' to '{new_filename}' in the specified directories.")

    for directory_path in directories:
        old_file_full_path = os.path.join(directory_path, old_filename)
        new_file_full_path = os.path.join(directory_path, new_filename)

        print(f"\nChecking directory: {directory_path}")
        try:
            if os.path.exists(old_file_full_path):
                # Check if the new filename already exists to prevent overwriting something important
                if os.path.exists(new_file_full_path):
                    print(f"  Warning: '{new_filename}' already exists in '{directory_path}'. Skipping rename to prevent overwrite.")
                else:
                    os.rename(old_file_full_path, new_file_full_path)
                    print(f"  Successfully renamed '{old_filename}' to '{new_filename}'")
            else:
                print(f"  '{old_filename}' not found in '{directory_path}'.")
        except FileNotFoundError:
            print(f"  Error: Directory '{directory_path}' not found.")
        except PermissionError:
            print(f"  Error: Permission denied to access files in '{directory_path}'.")
        except Exception as e:
            print(f"  An unexpected error occurred in '{directory_path}': {e}")

# List of directories where the renaming should occur
target_directories = [
    "/home/lishuhe/DysfluentWFST/result/multitudes/all/base_Greedy",
    "/home/lishuhe/DysfluentWFST/result/multitudes/all/base_WFST_ori",
    "/home/lishuhe/DysfluentWFST/result/multitudes/all/base_WFST_sub",
    "/home/lishuhe/DysfluentWFST/result/multitudes/all/kids_Greedy",
    "/home/lishuhe/DysfluentWFST/result/multitudes/all/kids_WFST_ori",
    "/home/lishuhe/DysfluentWFST/result/multitudes/all/kids_WFST_sub",
    "/home/lishuhe/DysfluentWFST/result/multitudes/all/handscript"
]

# Run the renaming function
rename_specific_file_in_directories(target_directories)