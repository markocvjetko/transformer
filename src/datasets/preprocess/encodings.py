###########
### v2 ####
###########


def encode_simple(doc, tok):
    sv = tok._special_vocab
    return [sv["<BOS>"], *tok.tokenize(doc["text"]), sv["<EOS>"]]


def encode_hr_en(doc, tok):
    sv = tok._special_vocab
    hr = tok.tokenize(doc["hr"])
    en = tok.tokenize(doc["en"])
    part1 = [sv["<BOS>"], sv["<2EN>"]] + hr + [sv["<SEP>"]] + en + [sv["<EOS>"]]
    part2 = [sv["<BOS>"], sv["<2HR>"]] + en + [sv["<SEP>"]] + hr + [sv["<EOS>"]]
    return part1 + part2


def encode_bs_en(doc, tok):
    sv = tok._special_vocab
    bs = tok.tokenize(doc["bs"])
    en = tok.tokenize(doc["en"])
    part1 = [sv["<BOS>"], sv["<2EN>"]] + bs + [sv["<SEP>"]] + en + [sv["<EOS>"]]
    part2 = [sv["<BOS>"], sv["<2BS>"]] + en + [sv["<SEP>"]] + bs + [sv["<EOS>"]]
    return part1 + part2


##############
##### v1 #####
##############


### -------
### CLASSLA
### -------


def encode_classla_hr(doc, tok, rm_lang_tag=False):
    sv = tok._special_vocab
    if rm_lang_tag:
        return [*tok.tokenize(doc["text"]), sv["<EOS>"]]
    else:
        return [sv["<HR>"], *tok.tokenize(doc["text"]), sv["<EOS>"]]


def encode_classla_bs(doc, tok, rm_lang_tag=False):
    sv = tok._special_vocab
    if rm_lang_tag:
        return [*tok.tokenize(doc["text"]), sv["<EOS>"]]
    else:
        return [sv["<BS>"], *tok.tokenize(doc["text"]), sv["<EOS>"]]


### -------
### PARALLEL CORPORA
### -------


def encode_macocu_hr_en(doc, tok, rm_lang_tag=False):
    sv = tok._special_vocab
    hr = tok.tokenize(doc["hr"])
    en = tok.tokenize(doc["en"])

    if rm_lang_tag:
        part1 = [sv["TRANSLATE"]] + hr + sv["<EN>"] + en + [sv["<EOS>"]]
        part2 = [sv["TRANSLATE"]] + en + sv["<HR>"] + hr + [sv["<EOS>"]]
    else:
        part1 = [sv["<TRANSLATE>"], sv["<HR>"]] + hr + [sv["<EN>"]] + en + [sv["<EOS>"]]
        part2 = [sv["<TRANSLATE>"], sv["<EN>"]] + en + [sv["<HR>"]] + hr + [sv["<EOS>"]]
    return part1 + part2


def encode_macocu_bs_en(doc, tok, rm_lang_tag=False):
    sv = tok._special_vocab
    bs = tok.tokenize(doc["bs"])
    en = tok.tokenize(doc["en"])
    if rm_lang_tag:
        part1 = [sv["TRANSLATE"]] + bs + sv["<EN>"] + en + [sv["<EOS>"]]
        part2 = [sv["TRANSLATE"]] + en + sv["<BS>"] + bs + [sv["<EOS>"]]
    else:
        part1 = [sv["<TRANSLATE>"], sv["<BS>"]] + bs + [sv["<EN>"]] + en + [sv["<EOS>"]]
        part2 = [sv["<TRANSLATE>"], sv["<EN>"]] + en + [sv["<BS>"]] + bs + [sv["<EOS>"]]
    return part1 + part2


### -------
### FINEWEB
### -------


def encode_fineweb_hr(doc, tok, rm_lang_tag=False):
    sv = tok._special_vocab
    if rm_lang_tag:
        return [*tok.tokenize(doc["text"]), sv["<EOS>"]]
    else:
        return [sv["<HR>"], *tok.tokenize(doc["text"]), sv["<EOS>"]]


def encode_fineweb_bs(doc, tok, rm_lang_tag=False):
    sv = tok._special_vocab
    if rm_lang_tag:
        return [*tok.tokenize(doc["text"]), sv["<EOS>"]]
    else:
        return [sv["<BS>"], *tok.tokenize(doc["text"]), sv["<EOS>"]]


def encode_fineweb_en(doc, tok, rm_lang_tag=False):
    sv = tok._special_vocab
    if rm_lang_tag:
        return [*tok.tokenize(doc["text"]), sv["<EOS>"]]
    else:
        return [sv["<EN>"], *tok.tokenize(doc["text"]), sv["<EOS>"]]
