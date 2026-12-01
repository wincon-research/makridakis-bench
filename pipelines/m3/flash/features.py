import numpy as np

CAT_MAP = {'MICRO': 0, 'MACRO': 1, 'INDUSTRY': 2, 'DEMOGRAPHIC': 3, 'FINANCE': 4, 'OTHER': 5}

def extract_features_for_freq(y, scale, cat, freq):
    yn = y / scale
    L = len(yn)
    l1 = yn[-1] if L >= 1 else 1.0
    l2 = yn[-2] if L >= 2 else l1
    l3 = yn[-3] if L >= 3 else l2
    l4 = yn[-4] if L >= 4 else l3
    l5 = yn[-5] if L >= 5 else l4

    if freq == 'MONTHLY':
        s_len = 12
        ls1 = yn[-12] if L >= 12 else yn[0]
        ls2 = yn[-13] if L >= 13 else ls1
        m_s = np.mean(yn[-12:]) if L >= 12 else np.mean(yn)
        std_s = np.std(yn[-12:]) if L >= 12 else np.std(yn)
        slope = (yn[-1] - yn[-12]) / 12.0 if L >= 12 else (yn[-1] - yn[0]) / float(L)
        m_short = np.mean(yn[-3:]) if L >= 3 else np.mean(yn)
        std_short = np.std(yn[-3:]) if L >= 3 else 0.0
        feat = [l1, l2, l3, l4, l5, ls1, ls2, m_s, std_s, slope, m_short, std_short, float(L), CAT_MAP.get(cat, 5)]
    elif freq == 'QUARTERLY':
        s_len = 4
        ls1 = yn[-4] if L >= 4 else yn[0]
        ls2 = yn[-5] if L >= 5 else ls1
        m_s = np.mean(yn[-4:]) if L >= 4 else np.mean(yn)
        std_s = np.std(yn[-4:]) if L >= 4 else np.std(yn)
        slope = (yn[-1] - yn[-4]) / 4.0 if L >= 4 else (yn[-1] - yn[0]) / float(L)
        feat = [l1, l2, l3, l4, l5, ls1, ls2, m_s, std_s, slope, float(L), CAT_MAP.get(cat, 5)]
    elif freq == 'YEARLY':
        m_s = np.mean(yn[-3:]) if L >= 3 else np.mean(yn)
        std_s = np.std(yn[-3:]) if L >= 3 else np.std(yn)
        slope = (yn[-1] - yn[-3]) / 3.0 if L >= 3 else (yn[-1] - yn[0]) / float(L)
        feat = [l1, l2, l3, l4, m_s, std_s, slope, float(L), CAT_MAP.get(cat, 5)]
    else: # OTHER
        m_s = np.mean(yn[-4:]) if L >= 4 else np.mean(yn)
        std_s = np.std(yn[-4:]) if L >= 4 else np.std(yn)
        slope = (yn[-1] - yn[-4]) / 4.0 if L >= 4 else (yn[-1] - yn[0]) / float(L)
        feat = [l1, l2, l3, l4, m_s, std_s, slope, float(L), CAT_MAP.get(cat, 5)]
    return feat
