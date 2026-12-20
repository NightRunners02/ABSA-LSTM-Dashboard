import { LstmConfig, TrainingSpeedPreset } from '../types/absa';

export interface TrainingSpeedPresetSpec {
  id: Exclude<TrainingSpeedPreset, 'custom'>;
  label: string;
  shortDesc: string;
  detailDesc: string;
  badgeText: string;
  buildConfig: (validRowsCount: number, current?: Partial<LstmConfig>) => LstmConfig;
}

export const TRAINING_SPEED_PRESETS: Record<
  Exclude<TrainingSpeedPreset, 'custom'>,
  TrainingSpeedPresetSpec
> = {
  super_fast: {
    id: 'super_fast',
    label: 'Super Cepat',
    shortDesc: 'Eksekusi tercepat untuk uji alur & eksplorasi awal',
    detailDesc:
      'Epoch ringkas (4), batch besar (512), sequence pendek (20), dimensi 16, dan Stop Val responsif (patience 1).',
    badgeText: 'Tercepat',
    buildConfig: (validRowsCount, current) => ({
      speedPreset: 'super_fast',
      maxWords: 2500,
      maxSeqLen: 20,
      embeddingDim: 16,
      lstmUnits: 16,
      dropout: 0.2,
      learningRate: 0.005,
      optimizer: 'adam',
      batchSize: validRowsCount > 40000 ? 512 : 256,
      epochs: 4,
      testSplit: 0.1,
      validationSplit: 1 / 9,
      splitMode: '80_10_10',
      randomSeed: current?.randomSeed ?? 42,
      earlyStopping: true,
      earlyStoppingMonitor: 'val_loss',
      earlyStoppingPatience: 1,
      earlyStoppingMinDelta: 0.002,
      restoreBestWeights: true,
      useClassWeights: current?.useClassWeights ?? true,
      aspectConditioning: current?.aspectConditioning ?? 'dual_embedding',
      maxTrainSamples: current?.maxTrainSamples ?? 0,
    }),
  },
  faster: {
    id: 'faster',
    label: 'Lebih Cepat',
    shortDesc: 'Keseimbangan kecepatan training dan akurasi model',
    detailDesc:
      'Epoch moderat (8), batch 256, sequence 28, dimensi 32, split 80/10/10 reproducible, dan Stop Val seimbang.',
    badgeText: 'Direkomendasikan',
    buildConfig: (validRowsCount, current) => ({
      speedPreset: 'faster',
      maxWords: 5000,
      maxSeqLen: 28,
      embeddingDim: 32,
      lstmUnits: 32,
      dropout: 0.25,
      learningRate: 0.003,
      optimizer: 'adam',
      batchSize: validRowsCount > 50000 ? 256 : 128,
      epochs: 8,
      testSplit: 0.1,
      validationSplit: 1 / 9,
      splitMode: '80_10_10',
      randomSeed: current?.randomSeed ?? 42,
      earlyStopping: true,
      earlyStoppingMonitor: 'val_loss',
      earlyStoppingPatience: 2,
      earlyStoppingMinDelta: 0.001,
      restoreBestWeights: true,
      useClassWeights: current?.useClassWeights ?? true,
      aspectConditioning: current?.aspectConditioning ?? 'dual_embedding',
      maxTrainSamples: current?.maxTrainSamples ?? 0,
    }),
  },
  standard: {
    id: 'standard',
    label: 'Standard',
    shortDesc: 'Kualitas riset penuh pada cakupan data terpilih',
    detailDesc:
      'Epoch penuh (15), batch 128, sequence 45, dimensi 64, learning rate 0.001, split 80/10/10, dan Stop Val patience 4.',
    badgeText: 'Kualitas Penuh',
    buildConfig: (_validRowsCount, current) => ({
      speedPreset: 'standard',
      maxWords: 8000,
      maxSeqLen: 45,
      embeddingDim: 64,
      lstmUnits: 64,
      dropout: 0.3,
      learningRate: 0.001,
      optimizer: 'adam',
      batchSize: 128,
      epochs: 15,
      testSplit: 0.1,
      validationSplit: 1 / 9,
      splitMode: '80_10_10',
      randomSeed: current?.randomSeed ?? 42,
      earlyStopping: true,
      earlyStoppingMonitor: 'val_loss',
      earlyStoppingPatience: 4,
      earlyStoppingMinDelta: 0.0005,
      restoreBestWeights: true,
      useClassWeights: current?.useClassWeights ?? true,
      aspectConditioning: current?.aspectConditioning ?? 'dual_embedding',
      maxTrainSamples: current?.maxTrainSamples ?? 0,
    }),
  },
};

export function getSpeedPresetLabel(preset?: TrainingSpeedPreset): string {
  switch (preset) {
    case 'super_fast':
      return 'Super Cepat';
    case 'faster':
      return 'Lebih Cepat';
    case 'standard':
      return 'Standard';
    case 'custom':
    default:
      return 'Kustom';
  }
}

export function buildPresetLstmConfig(
  preset: Exclude<TrainingSpeedPreset, 'custom'>,
  validRowsCount: number,
  current?: Partial<LstmConfig>
): LstmConfig {
  return TRAINING_SPEED_PRESETS[preset].buildConfig(validRowsCount, current);
}

export interface HyperparameterTooltipSpec {
  title: string;
  description: string;
  impact: string;
  recommendation: string;
}

export const HYPERPARAMETER_TOOLTIPS: Record<string, HyperparameterTooltipSpec> = {
  maxWords: {
    title: 'Maximum Words (Ukuran Kosakata)',
    description:
      'Membatasi jumlah kata unik teratas yang disimpan ke dalam vocabulary tokenizer.',
    impact:
      'Nilai lebih besar menangkap lebih banyak variasi kata, tetapi memperbesar ukuran layer Embedding, penggunaan memori GPU/WebGL, dan durasi training.',
    recommendation: '2.500 (Super Cepat), 5.000 (Lebih Cepat), 8.000 (Standard).',
  },
  maxSeqLen: {
    title: 'Max Sequence Length',
    description:
      'Panjang maksimum token per ulasan setelah padding atau pemotongan (truncation).',
    impact:
      'Sequence panjang mempertahankan konteks kalimat lebih utuh, namun memperlambat komputasi sekuensial LSTM secara linear dan menambah kebutuhan tekstur GPU.',
    recommendation: '20–32 token untuk ulasan aplikasi, 45 untuk analisis mendalam.',
  },
  embeddingDim: {
    title: 'Embedding Dimension',
    description:
      'Ukuran vektor representasi padat (dense vector) untuk setiap token kata dan aspek.',
    impact:
      'Dimensi tinggi memperkaya representasi semantik kata, tetapi meningkatkan jumlah parameter trainable dan risiko overfitting pada data kecil.',
    recommendation: '16 (ringan), 32 (seimbang), 64 (representasi kaya).',
  },
  lstmUnits: {
    title: 'LSTM Units',
    description:
      'Jumlah sel memori tersembunyi (hidden units) pada layer Long Short-Term Memory.',
    impact:
      'Unit lebih banyak meningkatkan kapasitas pemodelan pola bahasa kompleks, namun membutuhkan waktu komputasi per batch jauh lebih lama.',
    recommendation: '16–32 untuk kecepatan tinggi, 64 untuk kapasitas riset penuh.',
  },
  dropout: {
    title: 'Dropout Rate',
    description:
      'Persentase neuron yang dinonaktifkan secara acak saat training untuk mencegah ketergantungan berlebih.',
    impact:
      'Dropout terlalu rendah memicu overfitting; terlalu tinggi membuat model sulit belajar (underfitting).',
    recommendation: '0.20 – 0.35 untuk klasifikasi teks sentimen.',
  },
  learningRate: {
    title: 'Learning Rate',
    description:
      'Besar langkah pembaruan bobot jaringan saraf oleh optimizer di setiap batch.',
    impact:
      'Nilai tinggi mempercepat konvergensi awal namun berisiko loss tidak stabil; nilai rendah lebih presisi tetapi butuh epoch lebih banyak.',
    recommendation: '0.005 (Super Cepat), 0.003 (Lebih Cepat), 0.001 (Standard Adam).',
  },
  optimizer: {
    title: 'Optimizer',
    description:
      'Algoritma optimasi gradien untuk memperbarui bobot layer Embedding, LSTM, dan Dense.',
    impact:
      'Adam stabil dan cepat pada NLP; RMSprop cocok untuk sekuens berulang; SGD lebih lambat namun halus pada dataset besar.',
    recommendation: 'Adam direkomendasikan sebagai default utama ABSA-LSTM.',
  },
  batchSize: {
    title: 'Batch Size',
    description:
      'Jumlah sampel data yang diproses sekaligus dalam satu langkah maju-mundur (forward/backward pass).',
    impact:
      'Batch besar mempercepat epoch pada dataset 190rb+ baris, tetapi memakai tekstur GPU lebih besar. Sistem otomatis menyesuaikan batas aman WebGL perangkat.',
    recommendation: '256–512 (cepat pada dataset besar), 128 (generalisasi halus).',
  },
  epochs: {
    title: 'Maksimum Epoch',
    description:
      'Batas maksimal pengulangan seluruh dataset latih selama proses training.',
    impact:
      'Epoch lebih banyak memberi peluang konvergensi lebih dalam, namun memperpanjang total waktu kecuali dihentikan lebih awal oleh Stop Val.',
    recommendation: '4 (Super Cepat), 8 (Lebih Cepat), 12–15 (Standard dengan Stop Val).',
  },
  testSplit: {
    title: 'Train-Test Split',
    description:
      'Proporsi pemisahan data uji (Testing) secara stratified yang tidak pernah dilihat model saat training.',
    impact:
      'Test split lebih besar menghasilkan metrik evaluasi yang lebih stabil, sementara data latih menjadi sedikit berkurang.',
    recommendation: '80% Train / 20% Test adalah standar evaluasi ABSA.',
  },
  validationSplit: {
    title: 'Validation Split',
    description:
      'Persentase data dari Train Pool yang disisihkan untuk memantau val_loss dan val_acc setiap akhir epoch.',
    impact:
      'Menjadi acuan langsung bagi mekanisme Stop Val (Early Stopping) tanpa membocorkan data testing.',
    recommendation: '15% dari Train Pool (optimal untuk dataset besar).',
  },
  earlyStopping: {
    title: 'Stop Val (Early Stopping)',
    description:
      'Mekanisme penghentian otomatis jika performa pada data validasi tidak lagi membaik.',
    impact:
      'Menghemat waktu training secara signifikan sekaligus mencegah model menghafal data latih (overfitting).',
    recommendation: 'Selalu aktifkan pada dataset besar (>50.000 baris).',
  },
  earlyStoppingMonitor: {
    title: 'Monitor Metrik Validasi',
    description:
      'Metrik validasi yang dipantau Stop Val di akhir setiap epoch.',
    impact:
      'val_loss memantau penurunan galat (minimum lebih baik); val_acc memantau akurasi validasi (maksimum lebih baik).',
    recommendation: 'val_loss paling sensitif dan stabil untuk Early Stopping.',
  },
  earlyStoppingPatience: {
    title: 'Patience (Kesabaran Epoch)',
    description:
      'Jumlah epoch berturut-turut tanpa peningkatan bermakna sebelum training dihentikan otomatis.',
    impact:
      'Patience kecil (1–2) berhenti sangat cepat; patience besar (4+) memberi kesempatan model melewati dataran loss.',
    recommendation: '1 (Super Cepat), 2 (Lebih Cepat), 4 (Standard).',
  },
  earlyStoppingMinDelta: {
    title: 'Min Delta (Ambang Perubahan)',
    description:
      'Selisih perubahan minimum pada metrik validasi agar dianggap sebagai peningkatan yang valid.',
    impact:
      'Min delta lebih besar mengabaikan fluktuasi kecil sehingga Stop Val lebih cepat terpicu.',
    recommendation: '0.0005 – 0.002 tergantung mode kecepatan.',
  },
  restoreBestWeights: {
    title: 'Restore Best Weights',
    description:
      'Mengembalikan bobot model ke titik epoch terbaik menurut metrik validasi setelah training selesai atau dihentikan.',
    impact:
      'Memastikan evaluasi akhir & model tersimpan memakai bobot paling optimal, bukan epoch terakhir yang mungkin overfit.',
    recommendation: 'Direkomendasikan aktif.',
  },
  maxTrainSamples: {
    title: 'Cakupan Data Pelatihan',
    description:
      'Memilih jumlah baris valid yang digunakan dengan stratified sampling berproporsi seimbang atau seluruh dataset siap pakai (Full Dataset).',
    impact:
      'Training dijalankan di backend server via keyset pagination Supabase agar tab browser tidak membeku atau crash pada 20.000–194.935 baris.',
    recommendation: '1.000–20.000 untuk eksperimen cepat, Seluruh Data Siap Pakai untuk model final.',
  },
  aspectConditioning: {
    title: 'Mekanisme Pengkondisian Aspek',
    description:
      'Cara model LSTM menggabungkan informasi target aspek dengan teks ulasan.',
    impact:
      'Dual-Input menggabungkan embedding aspek langsung ke output LSTM sehingga akurasi multi-aspek biasanya lebih unggul.',
    recommendation: 'Dual-Input Aspect Embedding (Direkomendasikan).',
  },
  useClassWeights: {
    title: 'Balanced Class Weights',
    description:
      'Memberi penalti loss lebih besar pada kelas sentimen minoritas secara otomatis.',
    impact:
      'Meningkatkan Macro F1-Score saat distribusi Positif/Negatif/Netral sangat timpang.',
    recommendation: 'Aktifkan bila jumlah sentimen antar kelas tidak seimbang.',
  },
};
