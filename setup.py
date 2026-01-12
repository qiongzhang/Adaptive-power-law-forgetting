import numpy as np
import pandas as pd

### This section performs setup and formatting of the data

#imports data
resp_data = pd.read_csv('data/experiment1_data.csv', header=None)


#converts responses into a format i like (0 or 1 representing category A or B)
resps = np.array(resp_data.iloc[:, 1:]) - 1

#selects the appropriate stimulus file from the data.
stim_file_list = resp_data[0]

#generates stimulus name and value variables
stims_names = np.empty(resps.shape)
stims_values = np.empty((resps.shape[0], resps.shape[1], 6))

#populates stim names from appropriate files
for enum in enumerate(stim_file_list):
    stims_names[enum[0], :] = np.loadtxt(open('data/stimuli/stim_list_' + str(enum[1]) + '.csv'))

stims_names = stims_names.astype('int')

#determines actual stimulus values.
exp1_stims = np.array(
    [[0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 1, 0],
     [0, 0, 0, 0, 0, 1], [1, 1, 1, 1, 0, 1], [1, 1, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1], [1, 0, 1, 1, 1, 1],
     [1, 1, 0, 1, 1, 1], [1, 1, 1, 0, 1, 1], [1, 1, 1, 1, 1, 0], [0, 0, 0, 1, 0, 0]])
prototypes = np.array([[0, 0, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]])

#populates stim values array using names and values
stims_values = exp1_stims[stims_names]

### The following section sets up arrays which store when and how many times each exemplar has been seen

last_seen = np.zeros((resps.shape[0], resps.shape[1], 14))
#empty array of appropriate shape

isA_index = stims_names < 8
#is the stimulus an A stimulus?

times_seen = last_seen.copy()

last_seen.fill(-1)
times_seen.fill(0)


times_seen[np.arange(times_seen.shape[0]), 0, stims_names[:, 0]] = 1

last_seen[np.arange(last_seen.shape[0]), 0, stims_names[:, 0]] = 0
#fill with default values

#run down each trial, incrementing both the number of times the stimulus is seen and how long ago whenever it is encountered.
for i in range(1, resps.shape[1]):
    times_seen[:, i, :] = times_seen[:, i - 1, :]
    last_seen[:, i, :] = last_seen[:, i - 1, :] + (times_seen[:, i, :] != 0)

    last_seen[np.arange(last_seen.shape[0]), i, stims_names[:, i]] = 0
    times_seen[np.arange(last_seen.shape[0]), i, stims_names[:, i]] += 1

#deal with edge cases - for example, on a trial a stimulus has been seen, its last seen value should actually be its previous value
#plus 1, because we do not have any feedback as to its category yet. last_seen -1 means a stimulus has not bee introduced yet.
for i in range(0, resps.shape[1]):
    times_seen[np.arange(last_seen.shape[0]), i, stims_names[:, i]] -= 1
last_seen_bad = last_seen.__deepcopy__(1)
last_seen[times_seen == 0] = -1
last_seen[:, -1] = last_seen[:, -2] + 1
lstemp = last_seen.__deepcopy__(1)
lstemp[:, 1:616] = lstemp[:, 0:615]
last_seen[last_seen == 0] = lstemp[last_seen == 0] + 1
last_seen[last_seen == 0] = 1

#ans is the correct response for each trial
ans = stims_names < 7

#was the participant correct? this one looks odd, but its because I made bad choices on how to store resps and ans.
correct = resps != ans

#onehot coding of stimuli
stims_onehot = (np.arange(stims_names.max() + 1) == stims_names[..., None])

#some code for checking which order stimuli were seen in
first_idx = stims_onehot.argmax(axis=1)
first_seen = np.zeros((120, 616, 14))
first_seen[np.arange(120)[:, np.newaxis], first_idx, np.arange(14)] = True
first_seen_nt1 = first_seen.__deepcopy__(1)
first_seen_nt1[:, 0, :] = False
first_correct = (first_seen * correct[..., np.newaxis])

### The following section assigns conditions and trial sections, this is a pain due to lack of common factors...

ctrl_idx = np.arange(0, 60)  # hardcoded cos its easier sorry
exp_idx = np.arange(60, 120)

#control segments are just blocks of 56 trials
ctrl_segments = np.repeat(np.arange(0, 11), 56)  # see above
ctrl_segments = np.tile(ctrl_segments, (120, 1))

#experimental segments are more complex to work out
exp_segmentsV2 = list()
exp_indices = list()

#N.B This section really should import Dev. et al's Random integers, I can't remember why I didn't originally do this!
#This won't make a huge difference in practice but it should also have a seed. I was new to RNG when I wrote this...
#iterate over participants
for i in range(0, 120):
    templist = list()
    tempindx = list()
    #iterate over stimuli
    for j in range(0, 14):
        #arrange into 11 segments ordered, where the first few occurences of each stimuli are in the first segment, the
        #next few in the next segment etc. Unfortunately, we need to do some prime number division here, so to deal with
        #remainders, we randomly distributed the excess trials across all segments. As far as I am aware, this matches
        #the method used by devraj et al.
        #code wise - make a list of stimulus appearence indices in order, bin them into 11 segments with extra trials
        #spread randomly, then store as lists
        templist.append(np.where(stims_names[i] == j)[0])
        tarr = np.repeat(range(0, 11), len(templist[j]) // 11)
        tadd = np.floor(np.random.rand(len(templist[j]) % 11) * 11)
        tempindx.append(np.sort(np.append(tarr, tadd)))
    exp_segmentsV2.append(templist)
    exp_indices.append(tempindx)


exp_rep_segments = np.zeros((120, 616, 2))

#to make segments, make these lists into an array
exp_rep_segments[:, :, 1] = np.concatenate([item for row in exp_indices for item in row]).reshape(120, 616)
exp_rep_segments[:, :, 0] = np.concatenate([item for row in exp_segmentsV2 for item in row]).reshape(120, 616)

#this line looks complex, but just rearranges the array, instead of being trials ordered by segments, this becomes segments
#ordered by trials.
exp_rep_segments = np.take_along_axis(exp_rep_segments,
                                      np.broadcast_to(exp_rep_segments[:, :, 0].argsort(axis=-1)[:, :, np.newaxis],
                                                      (120, 616, 2)), axis=-2)
exp_rep_segments = exp_rep_segments[:, :, 1].astype('int')
# use indices to select stims.

#final default segments are here. array is ordered as follows [0-120 (participants), 0-616 (trials)], and value = segment
all_segments = np.concatenate((ctrl_segments[0:60], exp_rep_segments[60:]))
sequential_segments = ctrl_segments

#what are the exceptions
exeptions = ((stims_names == 6) | (stims_names == 13))

#the answers
ans = stims_names < 7

#are participants correct
correct = resps != ans

#this is a simple disctionary of all the relevant setup data for running analyses
exp1_data = {'resps': resps, 'correct': correct, 'stims_names':stims_names, 'stims_values':stims_values,'exp1_stims': exp1_stims, 'prototypes': prototypes, 'last_seen': last_seen, 'times_seen': times_seen}

#this array stores accuracy per segment (Correct Block-Data)
corrBD = np.empty((120, 11, 14))

#average number of times the current stimulus seen on each trial has been previously encountered per-segment (Average Number-Stimulus-Seen)
avgNSS = np.empty((120, 11, 2))

#average delay since last presentation of currently presented stimulus on each trial per-segment (Average Last-Stimulus-Seen)
avgLSS = np.empty((120, 11, 2))

#for all participants
for i in range(0, 120):
    #for all segments
    for j in range(0, 11):
        #index the correct segment
        idx = all_segments[i] == j
        #how many times has the current stimulus been seen before on each trial
        ts = (((times_seen[i,np.arange(0,616),stims_names[i]])[idx]).flatten()[((times_seen[i,np.arange(0,616),stims_names[i]])[idx] > 0).flatten()])
        #what is the delay since the current stimulus been seen last on each trial
        ls = (((last_seen[i,np.arange(0,616),stims_names[i]])[idx]).flatten()[((last_seen[i,np.arange(0,616),stims_names[i]])[idx] >= 0).flatten()])

        #average across trials in this segment
        avgNSS[i, j, 0] = ts.mean()
        #mediang across trials
        avgNSS[i, j, 1] = np.median(ts)
        #as above
        avgLSS[i, j, 0] = (ls).mean()
        avgLSS[i, j, 1] = np.median(ls)

        for k in range(0, 14):
            #now iterate over stimuli
            temp = idx * (stims_names[i] == k)
            temp = temp.astype('bool')
            #store the average accuracy for each stimulus for each segment - note, because in exp. cond. stimuli are not
            #appearing equally per-segment, this can ONLY be used on the group level, where these differences should
            #average out - per-individual these numbers will not be very interpretable.
            corrBD[i, j, k] = correct[i][temp].mean()


#this is a function for calculating accuracy in a way useful for plotting later. Lets you exclude trials (for appendix).
def calc_acc(resps, ans, incl = None):
    corrout = np.empty((120, 11, 14))
    correctt = resps!=ans

    # for all participants
    for i in range(0, 120):
        # for all segments
        for j in range(0, 11):
            # index the correct segment
            idx = all_segments[i] == j
            if incl is not None:
                idx = (all_segments[i] == j) * (incl[i])

            for k in range(0, 14):
                # now iterate over stimuli
                temp = idx * (stims_names[i] == k)
                temp = temp.astype('bool')
                # store the average accuracy for each stimulus for each segment - note, because in exp. cond. stimuli are not
                # appearing equally per-segment, this can ONLY be used on the group level, where these differences should
                # average out - per-individual these numbers will not be very interpretable.
                corrout[i, j, k] = correctt[i][temp].mean()
    return corrout