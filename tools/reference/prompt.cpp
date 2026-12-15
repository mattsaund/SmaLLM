// The prompts of llama.cpp's "tts" templates: renders the template of a
// speech model as llama-tts does before it speaks (common_chat_get_tts_prompt
// in common/chat.cpp), with the functions of common/chat-tts-norm.cpp, the
// dictionaries of the model and the letter-to-sound model of its mmproj file.
//
//   prompt MODEL MMPROJ CASES OUT      the template and dictionaries of MODEL
//   prompt FILE.jinja - CASES OUT      a template of its own, no dictionaries
//
// MMPROJ may be "-" for none. CASES holds a case on each line: the language,
// a tab, the voice, a tab and the text. OUT gets a line for each case: "= "
// and the prompt, or "! " and the error. In both files a newline in a text
// is "\n" and a backslash "\\". tests/golden/tts holds what this writes, and
// tests/golden.rs holds SmaLLM to it.
//
// It is built with llama.cpp's Jinja engine itself, its sources rather than
// its library, so that the engine of a tree with standard.patch is the one
// that runs (README.md):
//
//   c++ -O2 -std=c++17 tools/reference/prompt.cpp llama.cpp/common/jinja/*.cpp \
//       llama.cpp/common/chat-tts-norm.cpp llama.cpp/common/json.cpp \
//       llama.cpp/common/unicode.cpp -o prompt -Illama.cpp/include \
//       -Illama.cpp/ggml/include -Illama.cpp/tools/mtmd -Illama.cpp/common \
//       -Illama.cpp/vendor -Lllama.cpp/build/bin -lmtmd -lllama -lggml -lggml-base
#include "chat-tts-norm.h"
#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

static void quiet_log(enum ggml_log_level level, const char * text, void * user) {
    (void) user;
    if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr);
}

// "\n" and "\\" back to a newline and a backslash.
static std::string unescape(const std::string & line) {
    std::string out;
    for (size_t i = 0; i < line.size(); i++) {
        if (line[i] == '\\' && i + 1 < line.size()) {
            i++;
            out += line[i] == 'n' ? '\n' : line[i];
        } else {
            out += line[i];
        }
    }
    return out;
}

// A newline and a backslash as "\n" and "\\".
static std::string escape(const std::string & text) {
    std::string out;
    for (char c : text) {
        if (c == '\n') out += "\\n";
        else if (c == '\\') out += "\\\\";
        else out += c;
    }
    return out;
}

static std::string read_file(const char * path) {
    std::ifstream in(path, std::ios::binary);
    std::stringstream text;
    text << in.rdbuf();
    return text.str();
}

// The dictionaries of the model, as common_chat_templates_init reads them.
static std::shared_ptr<common_tts_dicts> dictionaries(const llama_model * model) {
    auto dicts = std::make_shared<common_tts_dicts>();
    for (int32_t i = 0; i < llama_model_meta_arr_n(model, "tokenizer.tts_dicts"); i++) {
        const std::string name = llama_model_meta_arr_str(model, "tokenizer.tts_dicts", i);
        const std::string keys = "tokenizer.tts_dict." + name + ".keys";
        const std::string values = "tokenizer.tts_dict." + name + ".values";
        const int32_t n = llama_model_meta_arr_n(model, keys.c_str());
        if (n < 0 || llama_model_meta_arr_n(model, values.c_str()) != n) {
            continue;
        }
        auto & dict = (*dicts)[name];
        for (int32_t j = 0; j < n; j++) {
            dict.keys.emplace_back(llama_model_meta_arr_str(model, keys.c_str(), j));
            dict.values.emplace_back(llama_model_meta_arr_str(model, values.c_str(), j));
        }
    }
    return dicts;
}

// The token's text, or nothing.
static std::string token_text(const llama_vocab * vocab, llama_token token) {
    return token == LLAMA_TOKEN_NULL ? "" : llama_vocab_get_text(vocab, token);
}

int main(int argc, char ** argv) {
    if (argc != 5) { fprintf(stderr, "usage: prompt MODEL|FILE.jinja MMPROJ CASES OUT\n"); return 2; }
    const std::string source_path = argv[1];
    const bool own = source_path.size() > 6 && source_path.substr(source_path.size() - 6) == ".jinja";
    std::string source, bos, eos;
    std::shared_ptr<common_tts_dicts> dicts = std::make_shared<common_tts_dicts>();
    mtmd_context * ctx = nullptr;
    if (own) {
        source = read_file(argv[1]);
    } else {
        llama_log_set(quiet_log, NULL);
        mtmd_helper_log_set(quiet_log, NULL);
        const char * cpu = getenv("REF_CPU_BACKEND");
        if (!cpu) { fprintf(stderr, "set REF_CPU_BACKEND to a libggml-cpu-*.so\n"); return 2; }
        if (!ggml_backend_load(cpu)) { fprintf(stderr, "cannot load backend %s\n", cpu); return 1; }
        llama_backend_init();
        llama_model_params mp = llama_model_default_params();
        mp.n_gpu_layers = 0;
        llama_model * model = llama_model_load_from_file(argv[1], mp);
        if (!model) { fprintf(stderr, "cannot load model\n"); return 1; }
        const char * tts = llama_model_chat_template(model, "tts");
        if (!tts) { fprintf(stderr, "the model has no tts template\n"); return 1; }
        source = tts;
        dicts = dictionaries(model);
        const llama_vocab * vocab = llama_model_get_vocab(model);
        bos = token_text(vocab, llama_vocab_bos(vocab));
        eos = token_text(vocab, llama_vocab_eos(vocab));
        if (std::string(argv[2]) != "-") {
            mtmd_context_params params = mtmd_context_params_default();
            params.use_gpu = false;
            params.print_timings = false;
            params.warmup = false;
            ctx = mtmd_init_from_file(argv[2], model, params);
            if (!ctx) { fprintf(stderr, "cannot load the mmproj file\n"); return 1; }
        }
    }
    common_tts_g2p g2p = [&](const std::string & word) {
        char buf[512];
        return ctx && mtmd_gen_audio_g2p(ctx, word.c_str(), buf, sizeof(buf)) > 0 ? std::string(buf) : std::string();
    };

    jinja::lexer lexer;
    const jinja::program program = jinja::parse_from_tokens(lexer.tokenize(source));
    std::ifstream cases(argv[3], std::ios::binary);
    std::ofstream out(argv[4], std::ios::binary);
    if (!cases || !out) { fprintf(stderr, "cannot open the files of cases\n"); return 1; }
    std::string line;
    double took = 0;
    int count = 0;
    while (std::getline(cases, line)) {
        const size_t tab1 = line.find('\t');
        const size_t tab2 = tab1 == std::string::npos ? tab1 : line.find('\t', tab1 + 1);
        if (tab2 == std::string::npos) { fprintf(stderr, "a case without two tabs\n"); return 1; }
        const std::string language = line.substr(0, tab1);
        const std::string voice = line.substr(tab1 + 1, tab2 - tab1 - 1);
        const std::string text = unescape(line.substr(tab2 + 1));
        const auto start = std::chrono::steady_clock::now();
        // common_chat_template_render with the variables of
        // common_chat_get_tts_prompt.
        try {
            jinja::context context(source);
            common_chat_tts_norm_add_builtins(context, dicts, g2p);
            auto message = jinja::mk_val<jinja::value_object>();
            message->insert("role", jinja::mk_val<jinja::value_string>("user"));
            message->insert("content", jinja::mk_val<jinja::value_string>(text));
            auto messages = jinja::mk_val<jinja::value_array>();
            messages->push_back(message);
            context.set_val("messages", messages);
            context.set_val("language", jinja::mk_val<jinja::value_string>(language));
            context.set_val("voice", jinja::mk_val<jinja::value_string>(voice));
            context.set_val("bos_token", jinja::mk_val<jinja::value_string>(bos));
            context.set_val("eos_token", jinja::mk_val<jinja::value_string>(eos));
            jinja::runtime runtime(context);
            const auto result = jinja::runtime::gather_string_parts(runtime.execute(program));
            out << "= " << escape(result->as_string().str()) << "\n";
        } catch (const std::exception & e) {
            out << "! " << escape(e.what()) << "\n";
        }
        took += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        count++;
    }
    fprintf(stderr, "%d prompts in %.2f s\n", count, took);
    if (ctx) mtmd_free(ctx);
    return 0;
}
