# -*- coding: utf-8 -*-
from __future__ import print_function
import logging
import torch
import numpy as np
from .line_ocr_engine import BaseEngineLineOCR
from pero_ocr.ocr_engine import transformer
from pero_ocr.decoding.confusion_networks import add_hypothese, best_cn_path


class TransformerEngineLineOCR(BaseEngineLineOCR):
    def __init__(self, json_def, device, batch_size=16, substitute_output_atomic: bool = True, beam_size: int = 1, beam_merging: str = "best"):
        super(TransformerEngineLineOCR, self).__init__(json_def, device, batch_size=batch_size,
                                                       model_type="transformer",
                                                       substitute_output_atomic=substitute_output_atomic)

        self.characters = list(self.characters) + [u'\u200B', '']
        self.beam_size = beam_size
        self.beam_merging = beam_merging

        self.sentence_boundary_ind = len(self.characters) - 2
        self.ignore_ind = len(self.characters) - 1

        self.logger = logging.getLogger(__name__)

        self.exported = False
        self.net = None
        self.load_net()
        self.logger.info(self.net)

        self.max_decoded_seq_length = int(self.config.get('max_decoded_seq_length', 210))
        self.token_separator = self.config.get('token_separator', '')

        # Tokens fed to the decoder before the sentence boundary (e.g. dataset and direction tokens).
        self.prefix_inds = [self.characters.index(token) for token in self.config.get('prefix_tokens', [])]
        if self.prefix_inds and not self.exported:
            raise ValueError('prefix_tokens are supported only for exported transformers.')
        self.first_decoded_index = len(self.prefix_inds) + 1

    def load_net(self):
        if self.device.type == "cpu":
            self.checkpoint += ".cpu"

        if 'exported' in self.config and self.config['exported']:
            net = torch.jit.load(self.checkpoint, map_location=self.device)
            self.exported = True

        else:
            net = transformer.build_net(net=self.net_name,
                                        input_height=self.line_px_height,
                                        input_channels=3,
                                        nb_output_symbols=len(self.characters) - 2)

            net.load_state_dict(torch.load(self.checkpoint, map_location=self.device))
            net.eval()

        self.net = net.to(self.device)

    def run_ocr(self, batch_data):
        with torch.no_grad():
            batch_data = np.transpose(batch_data, (0, 3, 1, 2))

            if batch_data.shape[3] < 1088:
                new_batch_data = np.zeros((batch_data.shape[0], batch_data.shape[1], batch_data.shape[2], 1088), dtype=batch_data.dtype)
                s = (1088 - batch_data.shape[3]) // 2
                new_batch_data[:, :, :, s:s+batch_data.shape[3]] = batch_data
                batch_data = new_batch_data

            if self.exported:
                if self.beam_size == 1:
                    labels, logits = self.transcribe_batch_exported(batch_data)
                else:
                    labels, logits = self.transcribe_batch_beam_search_exported(batch_data)
            else:
                labels, logits = self.transcribe_batch(batch_data, is_cached=True)

            if type(logits) == torch.Tensor:
                logits = logits.cpu().numpy()

            decoded = self.decode(labels)

        return decoded, logits

    def transcribe_batch_exported(self, inputs):
        state_dict = self.net.state_dict()
        net_dtype = state_dict[list(state_dict.keys())[0]].dtype

        lines = torch.from_numpy(inputs).to(self.device).to(net_dtype) / 255.0

        encoded_lines = self.net.encode(lines)
        encoded_lines = self.net.adapt(encoded_lines)

        partial_transcriptions = self.initial_transcriptions(lines.shape[0])
        alive_mask = torch.full((lines.shape[0],), 1, dtype=torch.long, device=self.device)
        decoder = ExportedDecoder(self.net, encoded_lines)

        logits = []

        for counter in range(self.max_decoded_seq_length):
            step_logits = decoder.step(partial_transcriptions)
            logits.append(step_logits)

            sampled_characters = torch.argmax(step_logits, dim=-1)

            surviving_lines = (sampled_characters != self.sentence_boundary_ind)
            alive_mask *= surviving_lines

            if sum(alive_mask) == 0:
                break

            if partial_transcriptions.shape[0] > lines.shape[-1] // 4:
                self.logger.warning(f'The transcription is getting way too long ({len(partial_transcriptions)}) for '
                                    f'the line ({lines.shape}), aborting it at shape {partial_transcriptions.shape}')
                break

            partial_transcriptions = torch.cat([partial_transcriptions, sampled_characters.unsqueeze(1)], dim=1)

        outs = self.postprocess_decoded(partial_transcriptions[:, self.first_decoded_index:], self.ignore_ind,
                                        self.sentence_boundary_ind)
        logits = torch.stack(logits).float().permute(1, 0, 2)

        return outs, logits

    def initial_transcriptions(self, count):
        start = self.prefix_inds + [self.sentence_boundary_ind]
        return torch.tensor([start] * count, dtype=torch.long, device=self.device)

    def transcribe_batch_beam_search_exported(self, inputs):
        labels = []
        logits = []

        for i in range(inputs.shape[0]):
            line_beam_labels, line_logits, line_beam_logprobs = self.transcribe_line_beam_search_exported(inputs[i:i+1])
            line_labels = self.merge_beams(line_beam_labels, line_beam_logprobs)
            labels.append(line_labels)
            logits.append(line_logits)

        logits = [line_logits.cpu().numpy() for line_logits in logits]

        return labels, logits

    def merge_beams(self, line_beam_labels, line_beam_logprobs):
        if self.beam_merging.lower() == "best":
            line_labels = line_beam_labels[0]

        elif self.beam_merging.lower() in ("cn", "confusion_network"):
            confusion_network = []
            for beam_labels, beam_logprob in zip(line_beam_labels, line_beam_logprobs):
                confusion_network = add_hypothese(confusion_network, beam_labels.cpu().numpy(), np.exp(beam_logprob.item()))

            line_labels = best_cn_path(confusion_network)

        else:
            raise ValueError(f"Unknown beam merging strategy: {self.beam_merging}")

        return line_labels

    def transcribe_line_beam_search_exported(self, inputs):
        state_dict = self.net.state_dict()
        net_dtype = state_dict[list(state_dict.keys())[0]].dtype

        lines = torch.from_numpy(inputs).to(self.device).to(net_dtype) / 255.0

        encoded_lines = self.net.encode(lines)
        encoded_lines = self.net.adapt(encoded_lines)
        encoded_lines = encoded_lines.repeat(1, self.beam_size, 1)

        partial_transcriptions = self.initial_transcriptions(self.beam_size)
        alive_mask = torch.full((self.beam_size,), 1, dtype=torch.long, device=self.device)
        decoder = ExportedDecoder(self.net, encoded_lines)

        beam_logprobs = torch.zeros((self.beam_size, 1), device=self.device)
        beam_logprobs[1:] = -float("inf")

        line_logits = []

        for counter in range(self.max_decoded_seq_length):
            step_logits = decoder.step(partial_transcriptions)
            line_logits.append(step_logits[0])

            logits = beam_logprobs + torch.nn.functional.log_softmax(step_logits, dim=-1)
            logits_flat = logits.flatten()

            vals, indices = torch.topk(logits_flat, self.beam_size)
            beam_idxs, logit_idxs = indices // step_logits.shape[1], indices % step_logits.shape[1]

            beam_logprobs = logits_flat.index_select(0, indices).view((self.beam_size, 1))

            surviving_lines = (logit_idxs != self.sentence_boundary_ind)
            alive_mask *= surviving_lines

            if torch.all(alive_mask == 0):
                break

            if partial_transcriptions.shape[0] > lines.shape[-1] // 4:
                self.logger.warning(f'The transcription is getting way too long ({len(partial_transcriptions)}) for '
                                    f'the line ({lines.shape}), aborting it at shape {partial_transcriptions.shape}')
                break

            partial_transcriptions = partial_transcriptions.index_select(0, beam_idxs)
            decoder.select(beam_idxs)
            partial_transcriptions = torch.cat([partial_transcriptions, logit_idxs.unsqueeze(1)], dim=1)

        labels = self.postprocess_decoded(partial_transcriptions[:, self.first_decoded_index:], self.ignore_ind,
                                          self.sentence_boundary_ind)
        logits = torch.stack(line_logits).float()

        return labels, logits, beam_logprobs

    def transcribe_batch(self, inputs, is_cached=False):
        lines = torch.from_numpy(inputs).to(self.device).float()
        lines /= 255.0

        encoded_lines = self.net.encode(lines)
        partial_transcripts = torch.tensor([self.sentence_boundary_ind] * len(inputs), dtype=torch.long,
                                           device=self.device).unsqueeze(0)
        alive_mask = torch.full((len(inputs),), 1, dtype=torch.long, device=self.device)

        _, batch, dim_model = encoded_lines.shape  # this is weird
        label_embs: torch.Tensor = torch.empty((0, batch, dim_model)).to(self.device)

        logits = []

        for counter in range(self.max_decoded_seq_length):
            label_embs = torch.cat((label_embs, self.net.dec_embeder(partial_transcripts[-1, :]).unsqueeze(0)))
            transformed = self.net.trans_decoder.infer(self.net.pos_encoder(label_embs), encoded_lines,
                                                       is_cached=is_cached)
            last_logits = self.net.dec_out_proj(transformed)
            logits.append(last_logits)

            samples = torch.argmax(last_logits, dim=-1)

            surviving_lines = (samples != self.sentence_boundary_ind)
            alive_mask *= surviving_lines

            if sum(alive_mask) == 0:
                break

            if len(partial_transcripts) > inputs.shape[-1] // 4:  # four pixels per letter is already ridiculous
                self.logger.warning(f'The transcription is getting way too long ({len(partial_transcripts)}) for '
                                    f'the line ({inputs.shape}), aborting it at shape {partial_transcripts.shape}')
                break

            partial_transcripts = torch.cat([partial_transcripts, samples.unsqueeze(0)], dim=0)

        outs = self.postprocess_decoded(partial_transcripts[1:].permute(1, 0), self.ignore_ind, self.sentence_boundary_ind)

        logits = torch.stack(logits).permute(1, 0, 2)

        return outs, logits

    def postprocess_decoded(self, transcripts, ignore_ind, sentence_boundary_ind):
        outputs = []
        for line in transcripts:
            legit_transcription = []
            for s in line:
                if s == sentence_boundary_ind:
                    break
                elif s == ignore_ind:
                    continue
                else:
                    legit_transcription.append(s)
            outputs.append(torch.tensor(legit_transcription, device=transcripts.device))

        return outputs

    def decode(self, labels):
        outputs = []
        for line_labels in labels:
            outputs.append(self.token_separator.join([self.characters[c] for c in line_labels]))
        return outputs


class ExportedDecoder:
    """Decoding steps of an exported transformer for one batch of encoded lines.

    Models exported with init_cache and decode_step_cached keep the attention keys and values of
    the tokens decoded so far, so each step runs only the new tokens through the decoder. Other
    exported models run decode_step over the whole transcription in every step.
    """

    def __init__(self, net, encoded_lines):
        self.net = net
        self.encoded_lines = encoded_lines
        self.cached = hasattr(net, 'decode_step_cached')
        self.length = 0
        self.keys = self.values = None
        if self.cached:
            self.memory_keys, self.memory_values = net.init_cache(encoded_lines)

    def step(self, transcriptions):
        """Logits of the token that follows each transcription in transcriptions [batch, length]."""
        if not self.cached:
            return self.net.decode_step(self.encoded_lines, transcriptions)

        positions = torch.arange(transcriptions.shape[1], device=transcriptions.device)
        for position in range(self.length, transcriptions.shape[1]):
            self.reserve(position + 1)
            logits = self.net.decode_step_cached(self.memory_keys, self.memory_values,
                                                 self.keys[:, :position + 1], self.values[:, :position + 1],
                                                 transcriptions[:, position], positions[position:position + 1])
            self.length = position + 1
        return logits

    def select(self, indices):
        """Reorder the lines of the batch (beams), as index_select of the transcriptions does."""
        if self.cached:
            self.keys[:, :self.length] = self.keys[:, :self.length].index_select(2, indices)
            self.values[:, :self.length] = self.values[:, :self.length].index_select(2, indices)

    def reserve(self, length):
        """The step writes into the caches in place; they grow by doubling, not by a copy per token."""
        if self.keys is not None and self.keys.shape[1] >= length:
            return
        shape = list(self.memory_keys.shape)
        shape[1] = 2 * length
        keys, values = self.memory_keys.new_empty(shape), self.memory_values.new_empty(shape)
        if self.keys is not None:
            keys[:, :self.length] = self.keys[:, :self.length]
            values[:, :self.length] = self.values[:, :self.length]
        self.keys, self.values = keys, values

