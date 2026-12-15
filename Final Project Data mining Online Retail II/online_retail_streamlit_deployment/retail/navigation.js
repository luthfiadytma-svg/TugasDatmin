// Komponen berada di dokumen Streamlit yang sama. Jangan sentuh bingkai hosting.
export default function moveToStart({parentElement, data}) {
  const el = parentElement.host || parentElement;
  const main = el.closest('[data-testid="stMain"]') || el.closest('section.main');
  if (!main || !data) return;
  const token = String(data.position);
  if (main.dataset.oriPosition === token) return;
  let frame = requestAnimationFrame(() => {
    frame = requestAnimationFrame(() => {
      if (!el.isConnected || main.dataset.oriPosition === token) return;
      main.dataset.oriPosition = token;
      main.scrollTo({top:0,left:0,behavior:"instant"});
    });
  });
  return () => cancelAnimationFrame(frame);
}
