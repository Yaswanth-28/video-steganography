"""Isolated algorithmic tests. Run `python -m unittest discover -s tests -v`."""
import hashlib
import unittest

import numpy as np

from benchmark import synthetic_scene
from mccaqim import core
from novel_qim import (decode_packet_v2, encode_packet_v2, extract_lattice_confidence,
                       frame_diverse_permutation, permutation_for, recover_packet)
from qim_v5_pilot import decode_packet, encode_packet


class NoveltyTests(unittest.TestCase):
    def setUp(self):
        self.key = hashlib.sha256(b'deterministic-research-key').digest()

    def test_distinct_frames_and_permutation_full_capacity(self):
        T, bpf, m = 32, 50, 288
        perm = frame_diverse_permutation(self.key, T, bpf, m + 32)
        self.assertEqual(len(perm), T*bpf)
        np.testing.assert_array_equal(np.sort(perm), np.arange(T*bpf))
        for bit in range(m+32):
            frames = np.flatnonzero(np.isin(perm, np.arange(bit*5,bit*5+5))) // bpf
            self.assertEqual(len(set(frames)), 5)

    def test_diverse_allocation_partially_filled_and_odd_frames(self):
        for t,bpf,groups in [(16,10,20),(17,10,32),(7,16,12),(5,10,10)]:
            perm=frame_diverse_permutation(self.key,t,bpf,groups)
            for i in range(groups):
                frames=np.flatnonzero(np.isin(perm,np.arange(i*5,i*5+5)))//bpf
                self.assertEqual(len(set(frames)),5)
            np.testing.assert_array_equal(np.sort(perm),np.arange(t*bpf))

    def test_interleaving_is_deterministic_and_keyed(self):
        p1=frame_diverse_permutation(self.key,32,50,320)
        p2=frame_diverse_permutation(self.key,32,50,320)
        p3=frame_diverse_permutation(hashlib.sha256(b'other').digest(),32,50,320)
        np.testing.assert_array_equal(p1,p2)
        self.assertFalse(np.array_equal(p1,p3))

    def test_baseline_encoding_and_decoding_are_unchanged(self):
        rng=np.random.default_rng(77)
        msg=rng.integers(0,2,288,dtype=np.uint8)
        old_tx,old_perm,_,_=encode_packet(msg,'rep5',1600,self.key,7)
        new_tx,new_perm,_,_=encode_packet_v2(msg,self.key,32,50,'random',7)
        np.testing.assert_array_equal(old_tx,new_tx)
        np.testing.assert_array_equal(old_perm,new_perm)
        old_dec,old_crc=decode_packet(old_tx,'rep5',len(msg),old_perm)
        new_dec,new_crc=decode_packet_v2(new_tx,new_perm,len(msg),'majority')
        np.testing.assert_array_equal(old_dec,new_dec)
        self.assertTrue(old_crc and new_crc)

    def test_noiseless_four_modes_and_one_flipped_copy(self):
        msg=np.random.default_rng(2).integers(0,2,288,dtype=np.uint8)
        for inter in ('random','frame_diverse'):
            tx,perm,_,_=encode_packet_v2(msg,self.key,32,50,inter)
            for decoder in ('majority','confidence'):
                score=(2*tx.astype(np.float64)-1)*0.7
                decoded,crc=decode_packet_v2(tx,perm,len(msg),decoder,score)
                np.testing.assert_array_equal(decoded,msg)
                self.assertTrue(crc)
            damaged=tx.copy()
            # slot housing the first packet bit's first repeated copy
            damaged[np.flatnonzero(perm==0)[0]] ^= 1
            for decoder in ('majority','confidence'):
                conf=(2*damaged.astype(np.float64)-1)*0.7
                dec,crc=decode_packet_v2(damaged,perm,len(msg),decoder,conf)
                np.testing.assert_array_equal(dec,msg)
                self.assertTrue(crc)

    def test_confidence_can_override_wrong_majority(self):
        msg=np.random.default_rng(15).integers(0,2,24,dtype=np.uint8)
        tx,p,_,_=encode_packet_v2(msg,self.key,16,18,'frame_diverse')
        # Wrong hard decisions for 3/5 copies but lower confidence than 2 correct ones.
        corrupted=tx.copy()
        scores=np.where(tx==1,0.95,-0.95).astype(float)
        for code_idx in [0,1,2]:
            slot=int(np.flatnonzero(p==code_idx)[0]);corrupted[slot]^=1
            scores[slot]=(1. if corrupted[slot] else -1.)*0.02
        hard,_=decode_packet_v2(corrupted,p,len(msg),'majority')
        soft,crc=decode_packet_v2(corrupted,p,len(msg),'confidence',scores)
        self.assertNotEqual(int(hard[0]),int(msg[0]))
        np.testing.assert_array_equal(soft,msg)
        self.assertTrue(crc)

    def test_confidence_matches_core_hard_qim_extraction(self):
        frames=synthetic_scene('pan',16,96,96)
        bits=np.random.default_rng(10).integers(0,2,16*10,dtype=np.uint8)
        stego=core.qim_embed(frames,bits,self.key,128.)
        original=core.qim_extract(stego,self.key,len(bits),128.)
        hard,scores=extract_lattice_confidence(stego,self.key,len(bits),128.)
        np.testing.assert_array_equal(original,hard)
        self.assertTrue(np.all((scores>=-1)&(scores<=1)))
        np.testing.assert_array_equal(hard,(scores>0).astype(np.uint8))

    def test_legacy_metadata_no_schema_dependency(self):
        msg=np.random.default_rng(12).integers(0,2,48,dtype=np.uint8)
        tx,perm,_,_=encode_packet_v2(msg,self.key,16,25,'random')
        expected=permutation_for(self.key,16,25,len(msg),'random')
        np.testing.assert_array_equal(perm,expected)


if __name__=='__main__':
    unittest.main()
