//! MADLAD-400 3B in Q8_0 on the GPU: its float weights are quantised to the
//! blocks the CPU's Q8_0 layers hold, so it fits a 12 GB card where its BF16
//! weights do, and translates as the CPU does in Q8_0.

use kjarni::DType;
use kjarni::translator::Translator;

async fn translate(gpu: bool, text: &str) -> String {
    let builder = Translator::builder("madlad400-3b").with_load_config(|c| c.dtype(DType::Q8_0));
    let builder = if gpu { builder.gpu() } else { builder.cpu() };
    let translator = builder.build().await.unwrap();
    translator.translate(text, "en", "de").await.unwrap()
}

#[tokio::test]
#[ignore = "downloads MADLAD-400 3B (11 GB) and needs a GPU"]
async fn q8_0_on_the_gpu_translates_as_q8_0_on_the_cpu() {
    let text = "The weather is lovely today, so we are going for a walk by the sea.";
    let gpu = translate(true, text).await;
    let cpu = translate(false, text).await;
    assert_eq!(gpu, cpu);
    assert!(gpu.contains("Meer"), "{gpu}");
}
