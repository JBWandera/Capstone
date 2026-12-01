// Built-in demo material, so the app can be shown with no road, no camera and
// no network: photos and a dashcam clip from data the models never trained on.
export type SamplePhoto = { file: string; place: string; credit: string; url?: string };
export type Samples = { photos: SamplePhoto[]; video: { file: string; place: string; credit: string } };

let cache: Promise<Samples> | null = null;
export function loadSamples(): Promise<Samples> {
  cache ??= fetch("/samples/samples.json").then((r) => r.json());
  return cache;
}

export async function sampleFile(path: string, name: string, type: string): Promise<File> {
  const blob = await (await fetch(path)).blob();
  return new File([blob], name, { type });
}
