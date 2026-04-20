# cython_tokenize.pyx
# Cython implementation of fast tokenization

stopwords = frozenset({
    'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can', 'had', 'her',
    'was', 'one', 'our', 'out', 'get', 'has', 'him', 'his', 'how', 'its',
    'may', 'new', 'now', 'old', 'see', 'way', 'who', 'did', 'she', 'use',
    'too', 'any', 'from', 'this', 'that', 'with', 'have', 'they', 'what', 'when',
    'where', 'which', 'their', 'there', 'been', 'more', 'will', 'other', 'about',
    'just', 'some', 'them', 'than', 'then', 'into', 'only', 'also', 'back', 'after',
    'over', 'such', 'most', 'because', 'through', 'before', 'your', 'very',
    'time', 'year', 'years', 'first', 'last', 'long', 'great', 'little', 'own',
    'well', 'find', 'here', 'many', 'said', 'each', 'made', 'move', 'must', 'make',
    'much', 'take', 'three', 'even', 'look', 'down', 'being', 'both',
    'could', 'between', 'same', 'never', 'under', 'around', 'should', 'above',
    'without', 'while', 'though', 'something', 'everything', 'nothing',
    'going', 'keep', 'put', 'still', 'every', 'want', 'given', 'coming', 'might',
    'became', 'becomes', 'along', 'another', 'among', 'however', 'throughout',
    'monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday',
    'january', 'february', 'march', 'april', 'june', 'july', 'august',
    'september', 'october', 'november', 'december',
})

cpdef list tokenize_text(text):
    cdef Py_ssize_t n = len(text)
    cdef Py_ssize_t i = 0
    cdef Py_ssize_t start = 0
    cdef str tok
    cdef list tokens = []

    while i < n:
        # Skip non-lowercase letters
        while i < n and not ('a' <= text[i] <= 'z'):
            i += 1
        if i >= n:
            break
        start = i
        while i < n and ('a' <= text[i] <= 'z'):
            i += 1
        if i - start >= 3:
            tok = text[start:i]
            if tok not in stopwords:
                tokens.append(tok)
    return tokens

cpdef list tokenize_batch(object texts):
    cdef int n = len(texts)
    cdef list result = [None] * n
    cdef int i
    for i in range(n):
        result[i] = tokenize_text(texts[i])
    return result
