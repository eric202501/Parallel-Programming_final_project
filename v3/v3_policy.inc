// 由 v3_analysis.py policy 產生，請勿手動修改。
// 來源：/home/ppl_project/v3/results/calib-final.csv（md5 f7ef2c0e74a30f265dbfe72b1e6cd849）
// 產生時間：2026-12-07T14:29:11+08:00；tie 門檻 3%；best fixed = v3b256
// 查表方式：N、H 各自取 log 尺度上最近的格點（剛好在中間時取較大的）。
namespace policy {
constexpr std::size_t kN[] = {1, 8, 32, 128, 512, 2048};
constexpr std::size_t kH[] = {128, 256, 768, 1024, 4096, 8192, 16384};
constexpr Config kTable[][7] = {
    {Config::B128, Config::B256, Config::B256, Config::B256, Config::B512, Config::B512, Config::B512},
    {Config::B256, Config::B256, Config::B256, Config::B512, Config::B512, Config::B512, Config::B512},
    {Config::B256, Config::B256, Config::B256, Config::B256, Config::B512, Config::B512, Config::B512},
    {Config::B128, Config::B128, Config::B128, Config::B128, Config::B512, Config::B512, Config::B512},
    {Config::W8, Config::W4, Config::B256, Config::B256, Config::B512, Config::B256, Config::B256},
    {Config::W8, Config::B128, Config::B256, Config::B256, Config::B512, Config::B256, Config::B256}
};
}  // namespace policy
