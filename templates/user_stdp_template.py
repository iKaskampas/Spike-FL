# Spike-FL: Open-Source Federated Learning Framework for Spiking Neural Networks
# Author: Ioannis Kaskampas
# Copyright 2026 Sorbonne Université, Centre National de la Recherche Scientifique
# License: GNU General Public License version 3 (see LICENSE)
# "The paper" in the comments is the Spike-FL paper of the same title (see README.md).
#
# Template for your own network in STDP training (Brian 2).
#
#   python main.py --dataset mnist --stdp --model user_stdp_template.py
#
# Define a function build_stdp_network(training) that returns a brian2.Network. Spike-FL
# finds the parts of the network by name, so keep these four names:
#
#   'inp'      PoissonGroup, one input per pixel (784 for MNIST). Spike-FL sets its rates.
#   'exc'      NeuronGroup of the excitatory neurons, with a variable `theta` (volt).
#   'inp_exc'  Synapses from 'inp' to 'exc', fully connected, with a variable `w`.
#   'sp_exc'   SpikeMonitor of 'exc'.
#
# training=True  builds the network a client trains: plastic synapses and adapting theta.
# training=False builds the fixed network used for labelling and testing; Spike-FL loads
#                the global `w` and `theta` into it after it is built.
#
# The clients exchange `w` of 'inp_exc' and `theta` of 'exc'; the server averages both.
# Everything else (number of neurons, neuron and synapse equations, the STDP rule, the
# inhibition) is yours to change. The presentation protocol stays that of Spike-FL: 350 ms
# per image and 150 ms rest, input rate p/4 Hz for pixel intensity p, and the input weights
# of each excitatory neuron normalised to a sum of 78 before every image.
#
# This example is the network of the paper (Fig. 6e) with the sizes and constants at the top.
from brian2 import *
import numpy as np

N_INPUT = 784           # MNIST pixels
N_EXC = 400             # excitatory neurons (and as many inhibitory neurons)
V_EXC_REST = -65 * mV
V_INH_REST = -60 * mV
W_EXC_INH = 10.4        # fixed weight, excitatory -> its inhibitory neuron
W_INH_EXC = 17.0        # fixed weight, inhibitory -> all other excitatory neurons
A_PLUS, A_MINUS = 0.01, 0.0001      # potentiation / depression
THETA_START = 20 * mV   # initial threshold offset
THETA_PLUS = '0.05 * mV'  # increase per spike (inserted into the reset statement)


def build_stdp_network(training):
    eqs = '''
    dv/dt = (v_rest - v + i_exc + i_inh) / tau_mem  : volt (unless refractory)
    i_exc = ge * -v                         : volt
    i_inh = gi * (v_inh_base - v)           : volt
    dge/dt = -ge/(1 * ms)                   : 1
    dgi/dt = -gi/(2 * ms)                   : 1
    dtimer/dt = 0.1                         : second
    '''
    reset = 'v = %r; timer = 0 * ms' % V_EXC_REST
    if training:   # adapting threshold offset
        exc_eqs = eqs + '''
        dtheta/dt = -theta / (1e7 * ms)         : volt
        '''
        reset += '; theta += ' + THETA_PLUS
    else:          # fixed threshold offset, set by Spike-FL
        exc_eqs = eqs + '''
        theta                                   : volt
        '''
    exc_eqs = Equations(exc_eqs, tau_mem=100 * ms, v_rest=V_EXC_REST, v_inh_base=-100 * mV)
    exc = NeuronGroup(N_EXC, exc_eqs, threshold='v > (theta - 72 * mV) and (timer > 5 * ms)',
                      refractory=5 * ms, reset=reset, method='euler', name='exc')
    exc.v = V_EXC_REST - 40 * mV
    exc.theta = THETA_START

    inh_eqs = Equations(eqs, tau_mem=10 * ms, v_rest=V_INH_REST, v_inh_base=-85 * mV)
    inh = NeuronGroup(N_EXC, inh_eqs, threshold='v > -40 * mV', refractory=2 * ms,
                      reset='v = -45 * mV', method='euler', name='inh')
    inh.v = V_INH_REST - 40 * mV

    exc_inh = Synapses(exc, inh, model='w : 1', on_pre='ge_post += w')
    exc_inh.connect(j='i')
    exc_inh.w = W_EXC_INH

    inh_exc = Synapses(inh, exc, model='w : 1', on_pre='gi_post += w')
    inh_exc.connect(True)
    inh_exc.w = ((-np.identity(N_EXC) + 1) * W_INH_EXC).reshape(-1)

    inp = PoissonGroup(N_INPUT, 0 * Hz, name='inp')

    model = 'w : 1'
    on_pre = 'ge_post += w'
    on_post = ''
    if training:   # triplet STDP, weights clipped to [0, 1]
        on_pre += '; pre = 1.; w = clip(w - %r * post1, 0, 1.0)' % A_MINUS
        on_post += 'post2bef = post2; w = clip(w + %r * pre * post2bef, 0, 1.0); post1 = 1.; post2 = 1.' % A_PLUS
        model += '''
        post2bef                        : 1
        dpre/dt   = -pre/(20 * ms)      : 1 (event-driven)
        dpost1/dt = -post1/(20 * ms)    : 1 (event-driven)
        dpost2/dt = -post2/(40 * ms)    : 1 (event-driven)
        '''
    # Initial weights of the global model. In the fixed network Spike-FL replaces them.
    weights = (np.random.random(N_INPUT * N_EXC) + 0.01) * 0.3 if training else 0.0
    inp_exc = Synapses(inp, exc, model=model, on_pre=on_pre, on_post=on_post, name='inp_exc')
    inp_exc.connect(True)
    inp_exc.delay = 'rand() * 10 * ms'
    inp_exc.w = weights

    sp_exc = SpikeMonitor(exc, name='sp_exc')
    net = Network([inp, exc, inh, inp_exc, exc_inh, inh_exc, sp_exc])
    net.run(0 * ms)
    return net
