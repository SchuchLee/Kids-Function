#!/usr/bin/env python
# coding: utf-8

# Encoder part, use wav2vec2 as a example.

from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor, Wav2Vec2PhonemeCTCTokenizer
import torch
import torchaudio
import json
from IPython.display import Audio,display
import numpy as np
import jiwer
import time
import os
from contextlib import redirect_stdout

start_time = time.time()

# Create result directory if it doesn't exist
result_dir = '/home/lishuhe/DysfluentWFST/result/multitudes/base_WFST_sub_BAN_add'
os.makedirs(result_dir, exist_ok=True)

# Load data configuration from JSON
with open('/home/lishuhe/DysfluentWFST/BAN_data.json', 'r') as f:
    data_config = json.load(f)

# load model and tokenizer
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-xlsr-53-phon-cv-ft")
model = Wav2Vec2ForCTC.from_pretrained("hslleo/kids_ASR_phoneme")


# Process all audio entries from 1 to 10
for audio_num in range(1, 3):
    audio_key = f"my_audio_{audio_num}"
    if audio_key not in data_config:
        print(f"Skipping {audio_key} - not found in data")
        continue
    
    try:
        audio_entry = data_config[audio_key]
        speaker = audio_entry["speaker"]
        output_file = os.path.join(result_dir, f"{speaker}.txt")
        
        # Open the output file and redirect stdout to it
        with open(output_file, 'w') as f, redirect_stdout(f):
            print(f"\n=== Processing {audio_key} ===")
            
            audio_input = audio_entry["audio_input"]
            ref_text = audio_entry["ref_text"]
            
            print(f'audio_input: {audio_input}')
            print(f'speaker: {speaker}')

            waveform, sample_rate = torchaudio.load(audio_input)
            with open(ref_text, 'r', encoding='utf-8-sig') as ref_f:
                ref_text = ref_f.read()
            
            # Preprocess text to remove BOM and other unwanted characters
            ref_text = ref_text.replace('\ufeff', '')  # Remove BOM character
            ref_text = ref_text.replace('\u200b', '')  # Remove zero-width space
            ref_text = ref_text.replace('\u200c', '')  # Remove zero-width non-joiner
            ref_text = ref_text.replace('\u200d', '')  # Remove zero-width joiner
            ref_text = ref_text.strip()  # Remove leading/trailing whitespace

            print(f"Sample rate: {sample_rate}")
            print(f'ref_text: {ref_text}')

            # Load pre-trained Wav2Vec 2.0 model and processor
            device = "cuda:4" if torch.cuda.is_available() else "cpu"

            # Resample audio to match the model's expected input sample rate (16kHz for Wav2Vec 2.0)
            waveform = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)(waveform)

            # Ensure waveform is mono and 1D before passing to the processor
            if waveform.ndim == 2:  # Expected [C, T] from torchaudio.load and resample
                if waveform.shape[0] == 1:  # Mono audio [1, T]
                    waveform = waveform.squeeze(0)  # Convert to [T]
                else:  # Stereo or multichannel audio [C, T] where C > 1
                    # Convert to mono by averaging channels. Alternatively, take the first channel: waveform = waveform[0]
                    print(f"Input audio has {waveform.shape[0]} channels. Converting to mono by averaging channels.")
                    waveform = torch.mean(waveform, dim=0)  # Convert to [T]
            elif waveform.ndim == 1:  # Already 1D [T]
                pass  # No change needed
            else:
                # Handle unexpected waveform dimensions
                raise ValueError(
                    f"Unexpected waveform dimension after resampling: {waveform.ndim}. Expected 1D or 2D tensor."
                )
            # At this point, waveform should be a 1D tensor: [sequence_length]

            input_values = processor(waveform, return_tensors="pt", device=device, sampling_rate=16000).input_values

            # Get logits from the model
            with torch.no_grad():
                logits = model(input_values).logits
                print(f'logits shape: {logits.shape}')

            # Decoding with WFST

            import torch
            print(torch.__version__)

            from utils.decoder import WFSTdecoder
            from utils.wper import W_PER
            import json
            from torch.utils.data import Dataset, DataLoader
            from torch.nn.utils.rnn import pad_sequence

            # config
            device = 'cpu' # only support cpu for now because of k2 framework
            phoneme_lexicon = json.load(open('/home/lishuhe/DysfluentWFST/config/lexicon.json'))
            ipa2cmu = json.load(open('/home/lishuhe/DysfluentWFST/config/ipa2cmu.json', 'r'))
            is_ipa = True

            def ipa_to_cmu(ipa_list):
                cmu_list = []
                for ipa in ipa_list:
                    if ipa in ipa2cmu:
                        cmu_value = ipa2cmu[ipa].split()[0]
                        cmu_list.append(cmu_value)
                    else:
                        continue
                        # cmu_list.append(f"<UNK:{ipa}>")
                return cmu_list

            # build WFST decoder
            decoder = WFSTdecoder(device=device, 
                                  phoneme_lexicon=phoneme_lexicon,
                                  is_ipa=is_ipa)

            # construct decoder and dataloader

            class MetadataDataset(Dataset):
                def __init__(self, meta_data):
                    self.meta_data = meta_data

                def __len__(self):
                    return len(self.meta_data)

                def __getitem__(self, idx):
                    sample_id, _, _ = self.meta_data[idx]
                    tensor = self.meta_data[idx]["tensor"]
                    ref_text = self.meta_data[idx]["ref_text"]
                    
                    return {"id": sample_id, "tensor": tensor, "ref_text": ref_text}
                
            # @staticmethod
            def collate_fn(batch):
                """Custom collate function to handle variable-length tensors."""
                ids = [item["id"] for item in batch]
                ref_texts = [item["ref_text"] for item in batch]
                tensors = [item["tensor"].squeeze(0) for item in batch]
                lengths = torch.tensor([t.size(0) for t in tensors], dtype=torch.int32)

                # Pad tensors to match lengths
                padded_tensors = pad_sequence(tensors, batch_first=True)

                return {"id": ids, "tensor": padded_tensors, "ref_text": ref_texts, "lengths": lengths}

            meta_data = [{
            'id': speaker,
            'tensor': logits,
            'ref_text': ref_text
            }]

            dataset = MetadataDataset(meta_data)
            dataloader = DataLoader(dataset, batch_size=1, collate_fn=collate_fn)

            for batch in dataloader:
                result = decoder.decode(batch, beta=5, num_beam=25,back=True,skip=False)[0]
                
            print(result.keys())

            print(f"ref_text: {ipa_to_cmu(result['ref_phonemes'])}")
            print(f"Transcription: {ipa_to_cmu(result['decode_phonemes'])}")
            print(f"Dysfluency: {result['ref_phonemes']}")

            def get_dys(item, type='repetition'):
                result = []
                for i in item:
                    if i['dysfluency_type'] == type:
                        result.append(i['phoneme'])
                        
                return result

            rep_detect = get_dys(result['dys_detect'], type='repetition')
            rep_detect = ipa_to_cmu(rep_detect)

            print(f"Repetition: {rep_detect}")

            # Calculate Phoneme Error Rate (PER)

            # Convert lists to space-separated strings
            reference_string = " ".join(ipa_to_cmu(result['ref_phonemes']))
            hypothesis_string = " ".join(ipa_to_cmu(result['decode_phonemes']))

            per = jiwer.wer(
                reference=reference_string,
                hypothesis=hypothesis_string
            )

            print(f"\nPhoneme Error Rate (PER): {per}")

            # Optionally, get detailed error breakdown
            detailed_result = jiwer.process_words(
                reference=reference_string,
                hypothesis=hypothesis_string
            )

            print("\n--- Detailed Error Statistics ---")
            print(f"Substitutions (S): {detailed_result.substitutions}")
            print(f"Deletions (D): {detailed_result.deletions}")
            print(f"Insertions (I): {detailed_result.insertions}")
            print(f"Hits (H): {detailed_result.hits}") # Correctly matched phonemes
            print(f"Total Reference Phonemes: {detailed_result.hits + detailed_result.substitutions + detailed_result.deletions}")

            # Verify the PER calculation: (S + D + I) / (H + S + D)
            calculated_per = (detailed_result.substitutions + detailed_result.deletions + detailed_result.insertions) / (detailed_result.hits + detailed_result.substitutions + detailed_result.deletions)
            print(f"Verified PER: {calculated_per}")

            def get_alignment_details(reference, hypothesis):
                """
                Performs sequence alignment based on edit distance to find substitution,
                deletion, and insertion errors.

                Args:
                    reference (list): List of phonemes in the reference sequence.
                    hypothesis (list): List of phonemes in the hypothesis sequence.

                Returns:
                    tuple: A tuple containing three lists:
                           - substitutions (list of tuples): (ref_phoneme, hyp_phoneme)
                           - deletions (list): List of phonemes deleted from the reference.
                           - insertions (list): List of phonemes inserted into the hypothesis.
                """
                n = len(reference)
                m = len(hypothesis)

                # Initialize DP matrix
                dp = np.zeros((n + 1, m + 1))

                # Base cases
                for i in range(n + 1):
                    dp[i][0] = i # Cost of deleting all i phonemes from reference
                for j in range(m + 1):
                    dp[0][j] = j # Cost of inserting all j phonemes from hypothesis

                # Fill DP matrix
                for i in range(1, n + 1):
                    for j in range(1, m + 1):
                        cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
                        dp[i][j] = min(
                            dp[i - 1][j] + 1,      # Deletion cost +1
                            dp[i][j - 1] + 1,      # Insertion cost +1
                            dp[i - 1][j - 1] + cost # Substitution/Match cost
                        )

                # Trace back the path to find errors
                substitutions = []
                deletions = []
                insertions = []

                i = n
                j = m
                while i > 0 or j > 0:
                    # Check the cost of a potential match/substitution
                    match_sub_cost = float('inf')
                    if i > 0 and j > 0:
                         match_sub_cost = dp[i - 1][j - 1] + (0 if reference[i - 1] == hypothesis[j - 1] else 1)

                    # Check the cost of a potential deletion
                    del_cost = float('inf')
                    if i > 0:
                        del_cost = dp[i - 1][j] + 1

                    # Check the cost of a potential insertion
                    ins_cost = float('inf')
                    if j > 0:
                        ins_cost = dp[i][j - 1] + 1

                    # Determine which move was taken based on minimal cost from previous state
                    # Prioritize match/sub, then deletion, then insertion
                    if i > 0 and j > 0 and dp[i][j] == match_sub_cost:
                        # This step came from a match or substitution
                        if reference[i - 1] != hypothesis[j - 1]:
                            # It was a substitution
                            substitutions.append((reference[i - 1], hypothesis[j - 1]))
                        # Move diagonally
                        i -= 1
                        j -= 1
                    elif i > 0 and dp[i][j] == del_cost:
                        # This step came from a deletion in the hypothesis relative to reference
                        # The reference phoneme reference[i-1] was deleted
                        deletions.append(reference[i - 1])
                        # Move up (only reference index moves back)
                        i -= 1
                    elif j > 0 and dp[i][j] == ins_cost:
                         # This step came from an insertion in the hypothesis relative to reference
                         # The hypothesis phoneme hypothesis[j-1] was inserted
                         insertions.append(hypothesis[j - 1])
                         # Move left (only hypothesis index moves back)
                         j -= 1
                    # Handle cases where we reach the start of one sequence
                    elif i > 0: # Remaining reference phonemes must be deletions
                         deletions.append(reference[i - 1])
                         i -= 1
                    elif j > 0: # Remaining hypothesis phonemes must be insertions
                         insertions.append(hypothesis[j - 1])
                         j -= 1

                # The lists were built by tracing back, so they are in reverse order
                substitutions.reverse()
                deletions.reverse()
                insertions.reverse()

                return substitutions, deletions, insertions

            # Your provided phoneme lists (using the same lists as before)
            ref_phonemes = ipa_to_cmu(result['ref_phonemes'])
            transcription = ipa_to_cmu(result['decode_phonemes'])

            # Get the alignment details
            sub_pairs, del_phonemes, ins_phonemes = get_alignment_details(ref_phonemes, transcription)

            print("\n--- Alignment Errors ---")

            print("\nSubstitutions (Reference -> Hypothesis):")
            if sub_pairs:
                for ref_p, hyp_p in sub_pairs:
                    print(f"{ref_p} -> {hyp_p}")
            else:
                print("No substitutions found.")

            print("\nDeletions (Phonemes present in Reference but missing in Hypothesis):")
            if del_phonemes:
                print(del_phonemes)
            else:
                print("No deletions found.")

            print("\nInsertions (Phonemes present in Hypothesis but missing in Reference):")
            if ins_phonemes:
                print(ins_phonemes)
            else:
                print("No insertions found.")

            #--------calculate wper--------

            def calculate_wper(sub_pairs, del_phonemes, ins_phonemes, ref_phonemes, transcription):
                """
                Calculate Weighted Phoneme Error Rate with additional penalty for specific phonemes.
                """
                # Define target phonemes that receive additional penalty
                target_phonemes = {'D', 'T', 'B', 'P', 'S', 'SH'}
                
                # Count punished errors
                punished_count = 0
                
                # Check substitutions
                for ref_p, hyp_p in sub_pairs:
                    if ref_p in target_phonemes or hyp_p in target_phonemes:
                        punished_count += 1
                        
                # Check deletions
                for del_p in del_phonemes:
                    if del_p in target_phonemes:
                        punished_count += 1
                        
                # Check insertions
                for ins_p in ins_phonemes:
                    if ins_p in target_phonemes:
                        punished_count += 1
                
                # Calculate WPER
                S = detailed_result.substitutions
                D = detailed_result.deletions
                I = detailed_result.insertions
                H = detailed_result.hits
                
                # Apply the formula: WPER = (S + D + I + P*0.2) / (H + S + D)
                wper = (S + D + I + punished_count * 0.2) / (H + S + D)
                
                return wper, punished_count

            # Calculate WPER
            wper, punished_errors = calculate_wper(sub_pairs, del_phonemes, ins_phonemes, ref_phonemes, transcription)

            print("\n--- Weighted PER Statistics ---")
            print(f"Number of punished errors (P): {punished_errors}")
            print(f"Weighted Phoneme Error Rate (WPER): {wper}")
            print(f"Regular PER for comparison: {per}")
            print(f"Additional penalty cost: {punished_errors * 0.2}")

            #--------calculate score--------
            print("\n--- Score Calculation ---")

            # Calculate duration of audio file in seconds
            audio_duration = len(waveform) / 16000  # since we resampled to 16kHz
            # Count words in reference text
            word_count = len(ref_text.split())

            # Calculate score using unified formula: WPER * duration / word_count
            score = wper * audio_duration / word_count

            print(f"\nAudio duration: {audio_duration:.2f} seconds")
            print(f"Word count in reference text: {word_count}")
            print(f"Score (WPER * duration / word_count): {score:.6f}")

    except Exception as e:
        print(f"Error processing {audio_key}: {e}")

# Print execution time at the end
end_time = time.time()
execution_time = end_time - start_time
print(f"\nTotal execution time: {execution_time:.2f} seconds")

