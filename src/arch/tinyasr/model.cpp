// arch/tinyasr/model.cpp - TinyASR (audio.cpp GGUF) family handler.
//
// general.architecture is "audiocpp"; the pack carries embedded config.json /
// tokens.json, a Zipformer2 encoder, a stateless two-token predictor, and a
// plain TDT transducer joiner (no duration head). Offline only.
//
// Ported from audio.cpp's TinyASR implementation
// (https://github.com/0xShug0/audio.cpp, Copyright 2026 ShugoAI LLC,
// Apache-2.0). The upstream TinyASR sources were also consulted while
// porting; this is not a clean-room implementation.

#include "tinyasr.h"

#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "transcribe-arch.h"
#include "transcribe-backend.h"
#include "transcribe-loader.h"
#include "transcribe-log.h"
#include "transcribe-meta.h"
#include "transcribe-weights-util.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace transcribe::tinyasr {

extern const Arch arch;

TinyAsrModel::~TinyAsrModel() {
    if (ctx_meta != nullptr) {
        ggml_free(ctx_meta);
        ctx_meta = nullptr;
    }
    weight_storage.reset();
    for (auto it = plan.scheduler_list.rbegin(); it != plan.scheduler_list.rend(); ++it) {
        safe_backend_free(*it);
    }
    plan.scheduler_list.clear();
    plan.primary = nullptr;
    plan.primary_kind = transcribe::BackendKind::Unknown;
}

namespace {

constexpr const char * kDefaultVariant = "tinyasr";

transcribe_status load_header(Loader & loader, const transcribe_model_load_params * params,
                              transcribe_model ** out_model) {
    (void) params;
    auto m = std::make_unique<TinyAsrModel>();
    m->arch = &arch;
    m->backend.clear();

    apply_tinyasr_invariants(*m);
    if (const auto st = read_capability_kv(loader.gguf(), m->caps); st != TRANSCRIBE_OK) {
        return st;
    }
    std::string variant = kDefaultVariant;
    if (const auto st = read_tinyasr_header(loader.gguf(), m->hp, m->token_raw, m->token_piece, m->banned, variant);
        st != TRANSCRIBE_OK) {
        return st;
    }
    m->variant = loader.variant().empty() ? variant : loader.variant();
    m->set_languages(m->hp.languages);
    std::vector<std::string> aliases = {"auto"};
    // Accept common region-tagged forms without changing the advertised set.
    for (const auto & base : m->hp.languages) {
        if (base == "en") {
            aliases.push_back("en-US");
            aliases.push_back("en-GB");
        } else if (base == "es") {
            aliases.push_back("es-ES");
            aliases.push_back("es-MX");
        } else if (base == "it") {
            aliases.push_back("it-IT");
        } else if (base == "pt") {
            aliases.push_back("pt-PT");
            aliases.push_back("pt-BR");
        }
    }
    m->set_language_aliases(std::move(aliases));
    m->caps.max_audio_ms = kMaxAudioMs;
    *out_model = m.release();
    return TRANSCRIBE_OK;
}

transcribe_status load_weights(Loader & loader, const transcribe_model_load_params * params,
                               transcribe_model * model) {
    auto * m = static_cast<TinyAsrModel *>(model);
    gguf_init_params init_params{};
    init_params.no_alloc = true;
    init_params.ctx = &m->ctx_meta;
    gguf_context * gguf_data = gguf_init_from_file(loader.path().c_str(), init_params);
    if (gguf_data == nullptr) {
        return TRANSCRIBE_ERR_GGUF;
    }
    const transcribe_backend_request backend_req =
        params != nullptr ? params->backend : TRANSCRIBE_BACKEND_AUTO;
    if (const auto st = transcribe::load_common::init_backends(
            backend_req, params != nullptr ? params->device : nullptr, "tinyasr", m->plan);
        st != TRANSCRIBE_OK) {
        gguf_free(gguf_data);
        return st;
    }
    m->backend = ggml_backend_name(m->plan.primary);
    m->primary_backend = m->plan.primary;
    if (const auto st = transcribe::load_common::load_weights(
            loader.path(), gguf_data, m->ctx_meta, m->plan, params, "tinyasr", m->weight_storage);
        st != TRANSCRIBE_OK) {
        gguf_free(gguf_data);
        return st;
    }
    gguf_free(gguf_data);
    return fill_tinyasr_host(*m);
}

transcribe_status init_context(transcribe_model * model, const transcribe_session_params * params,
                               transcribe_session ** out_ctx) {
    if (model->arch != &arch) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    auto session = std::make_unique<TinyAsrSession>();
    session->model = model;
    session->n_threads = params != nullptr ? params->n_threads : 0;
    session->kv_type = params != nullptr ? params->kv_type : TRANSCRIBE_KV_TYPE_AUTO;
    *out_ctx = session.release();
    return TRANSCRIBE_OK;
}

int32_t resolve_language(const TinyAsrModel & model, const char * language) {
    if (language == nullptr || std::strcmp(language, "auto") == 0) {
        return 0;
    }
    std::string base(language);
    // Accept region suffixes such as es-ES / pt-BR.
    for (const char separator : {'-', '_'}) {
        const size_t at = base.find(separator);
        if (at != std::string::npos) {
            base.resize(at);
        }
    }
    for (size_t i = 0; i < model.hp.languages.size(); ++i) {
        if (model.hp.languages[i] == language) {
            return static_cast<int32_t>(i);
        }
    }
    for (size_t i = 0; i < model.hp.languages.size(); ++i) {
        if (model.hp.languages[i] == base) {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

void populate_result(TinyAsrSession & session, const TinyAsrModel & model, const DecodedResult & decoded,
                     const std::string & text) {
    session.full_text = text;
    session.raw_text = text;
    session.has_result = true;
    session.result_kind = TRANSCRIBE_TIMESTAMPS_TOKEN;
    session.tokens.clear();
    session.words.clear();
    session.segments.clear();

    const int64_t frame_ms = 40;
    int64_t first_ms = 0;
    int64_t last_ms = 0;
    struct WordBuild {
        std::string text;
        int64_t t0 = 0;
        int64_t t1 = 0;
        int first_token = 0;
        int n_tokens = 0;
    };
    std::vector<WordBuild> word_builds;
    WordBuild current;
    auto flush_word = [&] {
        const std::string trimmed = [&] {
            size_t b = 0, e = current.text.size();
            while (b < e && current.text[b] == ' ') ++b;
            while (e > b && current.text[e - 1] == ' ') --e;
            return current.text.substr(b, e - b);
        }();
        if (!trimmed.empty()) {
            current.text = trimmed;
            word_builds.push_back(current);
        }
        current = {};
    };
    const std::string marker = "\xE2\x96\x81";
    for (size_t i = 0; i < decoded.tokens.size(); ++i) {
        const int32_t id = decoded.tokens[i];
        const int32_t frame = decoded.frames[i];
        const int64_t t0 = static_cast<int64_t>(frame) * frame_ms;
        const int64_t t1 = t0 + frame_ms;
        if (i == 0) {
            first_ms = t0;
        }
        last_ms = t1;
        std::string piece = id >= 0 && id < static_cast<int32_t>(model.token_piece.size())
            ? model.token_piece[static_cast<size_t>(id)]
            : std::string();
        std::string piece_spaces;
        for (size_t at = piece.find(marker); at != std::string::npos; at = piece.find(marker, at + 1)) {
            piece.replace(at, marker.size(), " ");
        }
        piece_spaces = piece;

        transcribe_session::TokenEntry te;
        te.id = id;
        te.text = piece_spaces;
        te.t0_ms = t0;
        te.t1_ms = t1;
        te.seg_index = 0;
        te.word_index = -1;
        session.tokens.push_back(std::move(te));

        // A leading word marker begins a new word; other pieces append.
        bool starts_word = !piece.empty() && piece.front() == ' ';
        if (starts_word && !current.text.empty()) {
            flush_word();
        }
        if (!piece.empty()) {
            if (current.text.empty()) {
                current.t0 = t0;
                current.first_token = static_cast<int>(i);
            }
            current.text += piece;
            current.t1 = t1;
            current.n_tokens += 1;
        }
    }
    flush_word();

    session.words.reserve(word_builds.size());
    for (size_t i = 0; i < word_builds.size(); ++i) {
        auto & wb = word_builds[i];
        // Recompute token spans by matching the token sequence order.
        transcribe_session::WordEntry we;
        we.text = wb.text;
        we.t0_ms = wb.t0;
        we.t1_ms = wb.t1;
        we.seg_index = 0;
        we.first_token = wb.first_token;
        we.n_tokens = std::max(wb.n_tokens, 0);
        session.words.push_back(std::move(we));
    }
    transcribe_session::SegmentEntry seg;
    seg.text = text;
    seg.t0_ms = first_ms;
    seg.t1_ms = last_ms;
    seg.first_word = 0;
    seg.n_words = static_cast<int>(session.words.size());
    seg.first_token = 0;
    seg.n_tokens = static_cast<int>(session.tokens.size());
    if (!text.empty() || !session.tokens.empty()) {
        session.segments.push_back(std::move(seg));
    }
}

transcribe_status run(transcribe_session * session, const float * pcm, int n_samples,
                      const transcribe_run_params * params) {
    if (session == nullptr || pcm == nullptr || n_samples <= 0) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (n_samples > kMaxAudioSamples) {
        return TRANSCRIBE_ERR_INPUT_TOO_LONG;
    }
    auto * gc = static_cast<TinyAsrSession *>(session);
    auto * gm = static_cast<TinyAsrModel *>(gc->model);
    if (gm == nullptr || gm->plan.scheduler_list.empty()) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (gc->poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }
    const int32_t language = resolve_language(*gm, params != nullptr ? params->language : nullptr);
    if (language < 0) {
        return TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE;
    }
    for (int i = 0; i < n_samples; ++i) {
        if (!std::isfinite(pcm[i]) || std::fabs(pcm[i]) > 1000.0f) {
            return TRANSCRIBE_ERR_INVALID_ARG;
        }
    }

    // Pad very short audio to 0.25 s so the fbank has at least 25 frames.
    std::vector<float> padded;
    const float * samples = pcm;
    int sample_count = n_samples;
    const int min_samples = 4000;
    if (sample_count < min_samples) {
        padded.assign(static_cast<size_t>(min_samples), 0.0f);
        std::copy(pcm, pcm + sample_count, padded.begin());
        samples = padded.data();
        sample_count = min_samples;
    }

    int mel_frames = 0;
    const int64_t t_mel = ggml_time_us();
    tinyasr_fbank(samples, static_cast<size_t>(sample_count), gc->mel, mel_frames);
    gc->t_mel_us = ggml_time_us() - t_mel;
    if (mel_frames < 25) {
        return TRANSCRIBE_ERR_INVALID_ARG;
    }
    if (gc->poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }

    if (const auto st = run_tinyasr_encoder(*gc, *gm, gc->mel.data(), mel_frames, language);
        st != TRANSCRIBE_OK) {
        return st;
    }
    if (gc->poll_abort()) {
        return TRANSCRIBE_ERR_ABORTED;
    }

    constexpr int beams = 4;
    DecodedResult decoded;
    std::string err;
    const int64_t t_dec = ggml_time_us();
    if (!decode_tinyasr(*gm, gc->enc_projected, gc->enc_frames, language, beams, decoded, err)) {
        log_msg(TRANSCRIBE_LOG_LEVEL_ERROR, "%s", err.c_str());
        return TRANSCRIBE_ERR_BACKEND;
    }
    gc->t_decode_us = ggml_time_us() - t_dec;
    const std::string text = decode_tinyasr_text(*gm, decoded.tokens);
    populate_result(*gc, *gm, decoded, text);
    gc->detected_language = gm->hp.languages[static_cast<size_t>(language)];
    return TRANSCRIBE_OK;
}

}  // namespace

const Arch arch = {
    "audiocpp",
    load_header,
    load_weights,
    init_context,
    run,
    nullptr,  // run_batch
    nullptr,  // stream_validate
    nullptr,  // stream_begin
    nullptr,  // stream_feed
    nullptr,  // stream_finalize
    nullptr,  // stream_reset
    nullptr,  // accepts_ext_kind
    nullptr,  // run_validate
    nullptr,  // diarize
    nullptr,  // langid
    nullptr,  // vad
    nullptr,  // turn
};

}  // namespace transcribe::tinyasr
