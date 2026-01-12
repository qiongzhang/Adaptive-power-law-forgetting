# This script is modified from "fit.py" from Hutchinson et al.'s repository.

import numpy as np
import scipy as sp


import models
import utils
from setup import *

FIT_TRIALS = np.arange(504, 616)   # last two 56-trial blocks

modelname = models.indGCM_M_wrapper
exp1_stims = exp1_data['exp1_stims']
#else use exemplars

def fit_participant(participant):   # fit one participant at a time (0-59 control and 60-119 experimental)
	np.random.seed(participant)   # reproducible random starts
	sv_t = exp1_data['stims_values'][participant, FIT_TRIALS]
	#what were the stimuli in the current segment

	rsp_t = exp1_data['resps'][participant, FIT_TRIALS]
	#what were the responses

	args = []
	args.append(sv_t)
	args.append(exp1_stims)

	args.append(rsp_t)

	ls_t = exp1_data['last_seen'][participant, FIT_TRIALS]
	args.append(ls_t)
	#do we need recency indices?

	#do we use forgetting?

	bnds = ([0, 20],[0,10], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1], [0, 1])
	#set parameter bounds
	out = np.zeros((30, 9))
	#set output shapte
	whereW = slice(2, 8)
	#where are attention weights

	for run in range(0, 30):
		#try many starts because slsqp is not global optimiser
		x0 = np.random.rand(len(bnds))
		#random starts
		x0[0] = x0[0] * 5
		#range for C param is larger so scale its random value

		#optimise! (slsqp)
		temp = sp.optimize.minimize(utils.jankWrap, x0=x0, args=(modelname,args),
		                            options={'disp': True}, method='SLSQP',
		                            constraints={"type": 'eq', "fun": lambda x: 1 - sum(x[whereW])},
		                            bounds=bnds)
		out[run, 0] = temp['fun']
		out[run, 1:] = temp['x']

	#sort by best fit
	sorted = np.argsort(out[:, 0])
	#save best parameters and fit per participant and segment
	best = out[sorted[0]]
	condition = 'control' if participant < 60 else 'experimental'
	return [participant, stim_file_list[participant], condition] + list(best)
