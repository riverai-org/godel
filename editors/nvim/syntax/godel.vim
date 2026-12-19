" Vim syntax file for Gödel (.gl and build.gl)
if exists("b:current_syntax")
  finish
endif

syn keyword godelKeyword fn let var const struct enum graph zone trait impl effect model module import pub inline type test deriving where lacks as is static self Self macro quote unquote splice
syn keyword godelControl if else match for in while return become break continue defer handle resume try with
syn keyword godelContract requires ensures invariant decreases modifies assert assume have reveal witness calc by forall exists old result sorry
syn keyword godelProof theorem lemma spec proof axiom inductive simp_set tactic
syn keyword godelOwnership own mut linear ghost comptime atomic
syn keyword godelLogical and or not
syn keyword godelBool true false
syn keyword godelType bool char str u8 u16 u32 u64 usize i8 i16 i32 i64 isize f32 f64 Unit Never Nat Int Prop Type Data Row
syn keyword godelStdType Option Result String Vec Slice List Box Zone Ref Simd IndexMap IndexSet HashMap HashSet BTreeMap BitSet SmallStr SmallVec4 SmallVec8 ArrayBuf Deque Column BitColumn Sym SymTable IndexVec Id ScopedMap Env Interner Symbol InvMutex RankedMutex LockToken GhostPermit Secret Task Chan
syn keyword godelCtor Some None Ok Err Nil Cons Public Private
syn keyword godelBuildRule workspace_name members default_vis bootstrap_toolchain register_toolchains toolchain_spec toolchain bootstrap filegroup genrule oci_image vendor_repo config_setting proto_lib glob_exclude glob select godel_lib godel_bin godel_test py_lib py_bin py_test cc_lib cc_bin cc_test sh_test lib bin bench flag dep remote

syn match godelAttribute "@\[[^\]]*\]"
syn match godelNumber "\<\(0x[0-9a-fA-F_]\+\|0b[01_]\+\|[0-9][0-9_]*\(\.[0-9][0-9_]*\)\?\([eE][+-]\?[0-9_]\+\)\?\)\(_\?[ui]\(8\|16\|32\|64\|size\)\|f32\|f64\)\?\>"
syn match godelOperator "==>\|<==>\|->\|=>\|<-\||>\|?\.\|?:\|+?\|-?\|*?\|+%\|-%\|\*%\|as%\|\.\.=\|\.\."

syn region godelString start=+[bfr]\?"+ skip=+\\\\\|\\"+ end=+"+
syn region godelTripleString start=+"""+ skip=+\\\\\|\\"+ end=+"""+
syn match godelChar "b\?'\([^'\\]\|\\.\)'"
syn match godelLineComment "//.*$"
syn match godelDocComment "//[/!].*$"
syn region godelBlockComment start="/\*" end="\*/" contains=godelBlockComment

hi def link godelKeyword Keyword
hi def link godelControl Conditional
hi def link godelContract PreProc
hi def link godelProof Statement
hi def link godelOwnership StorageClass
hi def link godelLogical Operator
hi def link godelBool Boolean
hi def link godelType Type
hi def link godelStdType Type
hi def link godelCtor Constant
hi def link godelBuildRule Function
hi def link godelAttribute PreProc
hi def link godelNumber Number
hi def link godelOperator Operator
hi def link godelTripleString String
hi def link godelString String
hi def link godelChar Character
hi def link godelDocComment SpecialComment
hi def link godelLineComment Comment
hi def link godelBlockComment Comment

let b:current_syntax = "godel"
