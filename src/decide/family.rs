//! What sets the families of decision models apart in what they are asked
//! and in how they answer. Where their scores are read is in
//! `model/decide.rs`.

use crate::model::DecisionFamily as Family;

/// Options a question may have at most.
pub const MOST_OPTIONS: usize = 255;

/// The parts of a noul's scale in Lev, from certainly no to certainly yes.
pub const RATINGS: usize = 9;

impl Family {
    /// Whether all questions of a request go into one prompt.
    pub(super) fn is_joint(self) -> bool {
        self == Family::Clef
    }

    /// Whether yes comes before no in the options of a noul.
    pub(super) fn yes_first(self) -> bool {
        use Family::*;
        matches!(
            self,
            Clef | OpenJev | GraniteSwitch | H2oLightning | Lfm2D1 | Lfm3D1 | Lfm3D1Omni
        )
    }

    /// Whether the options of a choice come in the order of their keys.
    pub(super) fn sorts_choices(self) -> bool {
        matches!(self, Family::Clef | Family::MiniCpmOcrJev)
    }

    /// Whether what a request says has to have the form that the model was
    /// trained on: text, objects and arrays, and no question without words.
    pub(super) fn is_strict(self) -> bool {
        self == Family::Decision2
    }

    /// Whether its models read a prompt both ways: every token sees those that
    /// come after it too.
    pub(super) fn reads_both_ways(self) -> bool {
        use Family::*;
        matches!(
            self,
            VllmD3 | Nemotron | Laya | Lfm2D1Omni | Lfm3D1 | Lfm3D1Omni
        )
    }

    /// Whether every option is scored at a token of its own.
    pub(super) fn marks_options(self) -> bool {
        matches!(self, Family::Kev | Family::Laya | Family::Lfm2D1Omni)
    }

    /// Whether the state may be null, to ask about images alone.
    pub(super) fn takes_no_state(self) -> bool {
        use Family::*;
        matches!(
            self,
            VllmD3 | Nemotron | Lfm2D1 | Lfm2D1Omni | Lfm3D1 | Lfm3D1Omni
        )
    }

    /// Whether the instructions of a question may be null.
    pub(super) fn takes_no_instructions(self) -> bool {
        use Family::*;
        matches!(self, VllmD3 | H2oLightning | MiniCpmOcrJev | Nemotron)
    }

    /// Whether the prompt has a place for images.
    pub(super) fn sees(self) -> bool {
        use Family::*;
        !matches!(
            self,
            Decision2 | Lev | Nimble | GraniteSwitch | Kev | Laya | Nemotron
        )
    }

    /// Whether options are told apart by the codes `A` to `ZZ`, which the
    /// prompt has next to them.
    pub(super) fn has_codes(self) -> bool {
        use Family::*;
        matches!(self, Lev | Nimble | PplxDecider | GraniteSwitch | VllmD3)
    }

    /// Whether this is one of Liquid AI's models on LFM3.
    pub(super) fn is_lfm3(self) -> bool {
        matches!(self, Family::Lfm3D1 | Family::Lfm3D1Omni)
    }

    /// Whether the descriptions of levels that are no text come back as text.
    pub(super) fn has_text_legend(self) -> bool {
        matches!(self, Family::Decision2 | Family::VllmD3)
    }
}
