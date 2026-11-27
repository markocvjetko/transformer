from torch.sparse import sampled_addmm


##################################
############## EU_MMLU ###########
##################################

def parse_eu_mmlu_hr(sample, tokenizer):

    question = (
        sample["Question"]
    )
    answers = [
        " " + sample["Choice_0"],
        " " + sample["Choice_1"],
        " " + sample["Choice_2"],
        " " + sample["Choice_3"],
    ]
    correct = sample["Answer"]

    question = [tokenizer._special_vocab["<BOS>"]] + tokenizer.tokenize(question, add_special=False)
    answers = [tokenizer.tokenize(a, add_special=False) for a in answers]
    correct = int(correct)

    return question, answers, correct



def parse_eu_mmlu_en(sample, tokenizer):

    question = (
        sample["Question"]
    )
    answers = [
        " " + sample["Choice_0"],
        " " + sample["Choice_1"],
        " " + sample["Choice_2"],
        " " + sample["Choice_3"],
    ]
    correct = sample["Answer"]

    question = [tokenizer._special_vocab["<BOS>"]] + tokenizer.tokenize(question, add_special=False)
    answers = [tokenizer.tokenize(a, add_special=False) for a in answers]
    correct = int(correct)

    return question, answers, correct

#######################################
############ BELEBELE #################
#######################################

def parse_belebele_hr(sample, tokenizer):

    question = (
        sample["flores_passage"]
        + "\n"
        + "Pitanje: "
        + sample["question"]
        + "\n"
        + "Odgovor:"
    )
    answers = [
        " " + sample["mc_answer1"],
        " " + sample["mc_answer2"],
        " " + sample["mc_answer3"],
        " " + sample["mc_answer4"],
    ]
    correct = sample["correct_answer_num"]

    question = [tokenizer._special_vocab["<BOS>"]] + tokenizer.tokenize(question, add_special=False)
    answers = [tokenizer.tokenize(a, add_special=False) for a in answers]
    correct = int(correct) - 1

    return question, answers, correct

def parse_belebele_en(sample, tokenizer):

    question = (
        sample["flores_passage"]
        + "\n"
        + "Question: "
        + sample["question"]
        + "\n"
        + "Answer:"
    )
    answers = [
        " " + sample["mc_answer1"],
        " " + sample["mc_answer2"],
        " " + sample["mc_answer3"],
        " " + sample["mc_answer4"],
    ]
    correct = sample["correct_answer_num"]

    question = [tokenizer._special_vocab["<BOS>"]] + tokenizer.tokenize(question, add_special=False)
    answers = [tokenizer.tokenize(a, add_special=False) for a in answers]
    correct = int(correct) - 1

    return question, answers, correct


################################
########### FLORES #############
################################



# prompt matches the parallel training data: <BOS> <2XX> source <SEP> -> target <EOS>
# returns (prompt token ids, reference text)


def parse_flores_bs_en(sample, tokenizer):

    original = sample["sentence_bos_Latn"]
    translation = sample["sentence_eng_Latn"]

    original = (
        [tokenizer._special_vocab["<BOS>"], tokenizer._special_vocab["<2EN>"]]
        + tokenizer.tokenize(original, add_special=False)
        + [tokenizer._special_vocab["<SEP>"]]
    )
    return original, translation


def parse_flores_en_bs(sample, tokenizer):

    original = sample["sentence_eng_Latn"]
    translation = sample["sentence_bos_Latn"]

    original = (
        [tokenizer._special_vocab["<BOS>"], tokenizer._special_vocab["<2BS>"]]
        + tokenizer.tokenize(original, add_special=False)
        + [tokenizer._special_vocab["<SEP>"]]
    )
    return original, translation


def parse_flores_hr_en(sample, tokenizer):

    original = sample["sentence_hrv_Latn"]
    translation = sample["sentence_eng_Latn"]

    original = (
        [tokenizer._special_vocab["<BOS>"], tokenizer._special_vocab["<2EN>"]]
        + tokenizer.tokenize(original, add_special=False)
        + [tokenizer._special_vocab["<SEP>"]]
    )
    return original, translation


def parse_flores_en_hr(sample, tokenizer):

    original = sample["sentence_eng_Latn"]
    translation = sample["sentence_hrv_Latn"]

    original = (
        [tokenizer._special_vocab["<BOS>"], tokenizer._special_vocab["<2HR>"]]
        + tokenizer.tokenize(original, add_special=False)
        + [tokenizer._special_vocab["<SEP>"]]
    )
    return original, translation



################################
########### COPA ###############
################################

def parse_copa_en(sample, tokenizer):

    if sample["question"] == "effect":
        connector = " Effect:"
    elif sample["question"] == "cause":
        connector = " Cause:"
        
    premise = (
        sample["premise"].strip()
        + connector
    )
    answers = [
        " " + sample["choice1"].strip(),
        " " + sample["choice2"].strip(),
    ]
    premise = [tokenizer._special_vocab["<BOS>"]] + tokenizer.tokenize(premise, add_special=False)
    answers = [tokenizer.tokenize(a, add_special=False) for a in answers]
    correct = sample["label"]

    return premise, answers, correct

    
def parse_copa_hr(sample, tokenizer):


    if sample["question"] == "effect":
        connector = " Posljedica:"
    elif sample["question"] == "cause":
        connector = " Uzrok:"
        
    premise = (
        sample["premise"].strip()
        + connector
    )
    answers = [
        " " + sample["choice1"].strip(),
        " " + sample["choice2"].strip(),
    ]

    premise = [tokenizer._special_vocab["<BOS>"]] + tokenizer.tokenize(premise, add_special=False)
    answers = [tokenizer.tokenize(a, add_special=False) for a in answers]
    correct = sample["label"]

    return premise, answers, correct
